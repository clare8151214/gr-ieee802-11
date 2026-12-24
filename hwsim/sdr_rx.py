#!/usr/bin/env python3
"""Receive 802.11a/g frames with gr-ieee802-11 and pass each MPDU to hwsim_bridge.py over UDP.

The PHY is upstream's hier block, generated once with:
    grcc -o hwsim examples/wifi_phy_hier.grc

Live from a HackRF:      ./sdr_rx.py --channel 11
From a recorded capture: ./sdr_rx.py --channel 11 --file capture.iq
(capture = hackrf_transfer -r capture.iq -f 2462000000 -s 20000000)

Two things in front of the PHY matter on a HackRF and on a small machine:
  * the DC offset is removed. It is perfectly self-correlated and otherwise
    keeps the short-preamble detector triggered almost all the time.
  * a burst gate drops everything that is not at least --squelch dB above the
    measured noise floor, so the PHY only works on the bursts. Each of the
    PHY's per-sample blocks costs about half a Raspberry Pi 4 core at 20 Msps.

Each datagram is an 8-byte header ('HWSM', signal dBm as int8, rate in
500 kbit/s units, frequency in MHz as uint16 LE) followed by the MPDU without
FCS; run the bridge with --rx-meta. The signal value is only the decoder's SNR
on top of an assumed --noise-floor, not a calibrated measurement.
"""
import argparse
import os
import signal
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pmt
from gnuradio import blocks, gr
from gnuradio import filter as gr_filter
import ieee802_11
from wifi_phy_hier import wifi_phy_hier

RATES = [6, 9, 12, 18, 24, 36, 48, 54]          # indexed by gr-ieee802-11 encoding
SUBTYPES = {(0, 4): 'probe-req', (0, 5): 'probe-resp', (0, 8): 'beacon', (0, 11): 'auth', (0, 12): 'deauth',
            (0, 13): 'action', (1, 8): 'block-ack-req', (1, 9): 'block-ack', (1, 11): 'rts', (1, 12): 'cts',
            (1, 13): 'ack', (2, 0): 'data', (2, 4): 'null', (2, 8): 'qos-data', (2, 12): 'qos-null'}


def channel_to_mhz(ch):
    if ch == 14:
        return 2484
    if 1 <= ch <= 13:
        return 2407 + 5 * ch
    return 5000 + 5 * ch



class burst_gate(gr.basic_block):
    """Pass only the stretches of input that rise above the noise floor.

    Everything is done per block of B samples with numpy on large chunks, so the cost is a few
    nanoseconds per sample; the PHY behind it then sees only the bursts. A burst is passed
    with `pre` blocks of lead-in and `hang` blocks of tail so that preambles are not clipped
    and short dips do not split a frame. Samples are passed through unchanged; the DC offset
    is only removed for the power measurement (the DC blocker behind the gate does the rest).
    """
    B = 32
    CHUNK = 1 << 16

    def __init__(self, margin_db, pre=4, hang=4):
        gr.basic_block.__init__(self, name='burst_gate', in_sig=[np.complex64], out_sig=[np.complex64])
        self.margin, self.pre, self.hang = 10 ** (margin_db / 10), pre, hang
        self.floor, self.dc = None, 0j
        self.since = 1 << 20                    # blocks since the last one above threshold
        self.n_in = self.n_out = 0
        self.set_output_multiple(self.B)
        # work on large chunks: a Python block pays a fixed price per call, not per sample
        self.set_min_output_buffer(4 * self.CHUNK)
        self.set_min_noutput_items(self.CHUNK)

    def forecast(self, noutput_items, ninputs):
        return [max(noutput_items, (self.pre + 2) * self.B)] * ninputs

    def general_work(self, input_items, output_items):
        x, out = input_items[0], output_items[0]
        B, pre = self.B, self.pre
        nb = min(len(x) // B, len(out) // B + pre)
        if nb <= pre:
            return 0
        # Block power from every second sample, with the DC offset taken out first: at low
        # gain the offset is many times stronger than the noise and would set the floor.
        half = x[:nb * B:2]
        if self.floor is None:
            self.dc = complex(half.mean())
        y = half - np.complex64(self.dc)
        v = y.view(np.float32).reshape(nb, B)
        p = np.einsum('ij,ij->i', v, v)
        if nb >= 64 or self.floor is None:
            self.dc += 0.1 * complex(y[::8].mean())
            # Noise estimate from the quiet quarter of this chunk. It follows downward at once
            # but creeps upward slowly: a chunk that lies entirely inside a strong frame would
            # otherwise lift the floor by tens of dB and close the gate on everything after it.
            est = max(float(np.partition(p, nb // 4)[nb // 4]) * 1.13, 1e-12)
            if self.floor is None or est < self.floor:
                self.floor = est
            else:
                self.floor = min(est, self.floor * 1.01)
        trig = p > self.floor * self.margin
        ar = np.arange(nb)
        last = np.maximum.accumulate(np.where(trig, ar, -1 - self.since))
        emit = (ar - last) <= self.hang         # the block itself or one shortly before it triggered
        ahead = trig.copy()
        for k in range(1, pre + 1):             # ... or one of the next `pre` blocks does
            ahead[:-k] |= trig[k:]
        emit |= ahead
        m = nb - pre                            # the last `pre` blocks wait for the data after them
        self.since = int(min(ar[m - 1] - last[m - 1], 1 << 20))
        keep = emit[:m]
        n = int(np.count_nonzero(keep)) * B
        if n:
            np.compress(keep, x[:m * B].reshape(m, B), axis=0, out=out[:n].reshape(-1, B))
        self.consume(0, m * B)
        self.n_in += m * B
        self.n_out += n
        return n

    def floor_db(self):
        return 10 * np.log10(self.floor / (self.B / 2) + 1e-20) if self.floor else float('nan')

class udp_pdu_sink(gr.basic_block):
    """Message sink: forwards decoded MPDUs as UDP datagrams and keeps counts."""

    def __init__(self, dst, mhz, noise_floor, verbose):
        gr.basic_block.__init__(self, name='udp_pdu_sink', in_sig=None, out_sig=None)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.dst, self.mhz, self.noise_floor, self.verbose = dst, mhz, noise_floor, verbose
        self.count = 0
        self.kinds = {}
        self.transmitters = {}
        self.message_port_register_in(pmt.intern('in'))
        self.set_msg_handler(pmt.intern('in'), self.handle)

    def handle(self, msg):
        meta, frame = pmt.car(msg), bytes(pmt.u8vector_elements(pmt.cdr(msg)))
        snr = pmt.to_python(pmt.dict_ref(meta, pmt.intern('snr'), pmt.from_double(0.0)))
        enc = pmt.to_python(pmt.dict_ref(meta, pmt.intern('encoding'), pmt.from_long(0)))
        sig = int(max(-127, min(0, self.noise_floor + snr)))
        rate = RATES[enc] if 0 <= enc < len(RATES) else 6
        try:
            self.sock.sendto(b'HWSM' + struct.pack('<bBH', sig, int(rate * 2), self.mhz) + frame, self.dst)
        except OSError:
            pass
        self.count += 1
        kind = SUBTYPES.get(((frame[0] >> 2) & 3, frame[0] >> 4), 'other') if frame else 'empty'
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        if len(frame) >= 16:
            ta = frame[10:16].hex(':')
            self.transmitters[ta] = self.transmitters.get(ta, 0) + 1
        if self.verbose:
            print('%-13s len=%4d %2d Mbit/s snr=%5.1f dB' % (kind, len(frame), rate, snr), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--channel', type=int, help='Wi-Fi channel number')
    g.add_argument('--freq', type=int, help='centre frequency in MHz')
    ap.add_argument('--file', help='read interleaved int8 IQ (hackrf_transfer format) instead of the HackRF')
    ap.add_argument('--device', default='hackrf=0', help='osmosdr device string')
    ap.add_argument('--lna', type=int, default=24, help='HackRF LNA (IF) gain, 0-40 dB in 8 dB steps')
    ap.add_argument('--vga', type=int, default=12, help='HackRF VGA (baseband) gain, 0-62 dB in 2 dB steps')
    ap.add_argument('--amp', action='store_true', help='enable the HackRF front-end amplifier')
    ap.add_argument('--sensitivity', type=float, default=0.56, help='short-preamble detection threshold')
    ap.add_argument('--squelch', type=float, default=5.0,
                    help='pass only bursts this many dB above the noise floor to the PHY (default 5; '
                         'lower catches weaker frames but lets more noise through, which costs speed)')
    ap.add_argument('--no-squelch', action='store_true', help='feed every sample to the PHY (slow)')
    ap.add_argument('--no-dc-block', action='store_true', help='leave the DC offset in (only for an SDR without one)')
    ap.add_argument('--udp', default='127.0.0.1:52001', help='bridge address')
    ap.add_argument('--noise-floor', type=float, default=-95.0, help='dBm assumed for signal = floor + SNR')
    ap.add_argument('--stats', type=float, default=5.0, help='seconds between stat lines')
    ap.add_argument('-v', '--verbose', action='store_true', help='print every decoded frame')
    args = ap.parse_args()

    mhz = args.freq or channel_to_mhz(args.channel)
    samp_rate = 20e6
    host, port = args.udp.rsplit(':', 1)

    tb = gr.top_block('sdr_rx')
    if args.file:
        raw = blocks.file_source(gr.sizeof_char, args.file, False)
        src = blocks.interleaved_char_to_complex(False, 128.0)
        tb.connect(raw, src)
        total = os.path.getsize(args.file) // 2
    else:
        import osmosdr
        src = osmosdr.source(args.device)
        src.set_sample_rate(samp_rate)
        src.set_center_freq(mhz * 1e6)
        src.set_gain(14 if args.amp else 0, 'RF')
        src.set_gain(args.lna, 'IF')
        src.set_gain(args.vga, 'BB')
        src.set_bandwidth(samp_rate)
        total = 0

    try:
        src.set_min_output_buffer(4 * burst_gate.CHUNK)     # hand the gate large chunks
    except (AttributeError, RuntimeError):
        pass
    chain = [src]
    gate = None
    if not args.no_squelch:
        gate = burst_gate(args.squelch)
        chain.append(gate)
    if not args.no_dc_block:
        # behind the gate this runs on the bursts only
        chain.append(gr_filter.dc_blocker_cc(32, False))
    phy = wifi_phy_hier(bandwidth=samp_rate, chan_est=ieee802_11.LS, encoding=ieee802_11.BPSK_1_2,
                        frequency=mhz * 1e6, sensitivity=args.sensitivity)
    sink = udp_pdu_sink((host, int(port)), mhz, args.noise_floor, args.verbose)
    tb.connect(*chain, phy)
    tb.connect(phy, blocks.null_sink(gr.sizeof_gr_complex))     # unused transmit half
    tb.msg_connect((phy, 'mac_out'), (sink, 'in'))

    def consumed():
        """Input samples taken so far (the osmosdr source is a hier block and cannot be asked)."""
        if args.file:
            return src.nitems_written(0)
        if gate:
            return gate.n_in
        return chain[1].nitems_read(0) if len(chain) > 1 else 0

    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    print('sdr_rx: %d MHz, %s -> udp:%s:%s' % (mhz, args.file or args.device, host, port), flush=True)
    t0 = time.time()
    tb.start()
    last, last_n = t0, 0
    eof_at = 0.0
    try:
        while not stop:
            time.sleep(0.2)
            done = consumed()
            # the hier block's idle transmit half never finishes, so end-of-file is detected here
            if total and done >= total:
                eof_at = eof_at or time.time()
                if time.time() - eof_at > 1.5:          # let the decoder drain
                    break
            if args.stats and time.time() - last >= args.stats:
                now = time.time()
                passed = 100.0 * gate.n_out / max(1, gate.n_in) if gate else 100.0
                print('stats frames=%d %.1f Msps in, %.0f%% past the gate, floor %.1f dBFS %s' % (
                    sink.count, (done - last_n) / (now - last) / 1e6, passed,
                    gate.floor_db() if gate else float('nan'), sink.kinds), flush=True)
                last, last_n = now, done
    finally:
        dt = (eof_at or time.time()) - t0
        done = consumed()
        passed = 100.0 * gate.n_out / max(1, gate.n_in) if gate else 100.0
        tb.stop()
        tb.wait()
    print('done: %d frames in %.1f s  kinds=%s' % (sink.count, dt, sink.kinds))
    print('input: %.2f s of signal, %.1f%% passed the gate, processed at %.2fx real time' % (
        done / samp_rate, passed, done / samp_rate / dt))

    for ta, n in sorted(sink.transmitters.items(), key=lambda kv: -kv[1])[:10]:
        print('  transmitter %s  %d frames' % (ta, n))


if __name__ == '__main__':
    main()
