#!/usr/bin/env python3
"""Receive 802.11a/g frames with gr-ieee802-11 and pass each MPDU to hwsim_bridge.py over UDP.

The PHY is upstream's hier block, generated once with:
    grcc -o hwsim examples/wifi_phy_hier.grc

Live from a HackRF:      ./sdr_rx.py --channel 11
From a recorded capture: ./sdr_rx.py --channel 11 --file capture.iq
(capture = hackrf_transfer -r capture.iq -f 2462000000 -s 20000000)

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
    ap.add_argument('--no-dc-block', action='store_true', help='do not remove the DC offset before the PHY')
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
    phy = wifi_phy_hier(bandwidth=samp_rate, chan_est=ieee802_11.LS, encoding=ieee802_11.BPSK_1_2,
                        frequency=mhz * 1e6, sensitivity=args.sensitivity)
    sink = udp_pdu_sink((host, int(port)), mhz, args.noise_floor, args.verbose)
    probe = blocks.probe_rate(gr.sizeof_gr_complex)
    if args.no_dc_block:
        tb.connect(src, phy)
    else:
        # The HackRF's DC offset is perfectly self-correlated, so it trips the short-preamble
        # detector continuously. 802.11 OFDM leaves the centre subcarrier empty, so removing
        # DC costs nothing.
        dc = gr_filter.dc_blocker_cc(64, True)
        tb.connect(src, dc, phy)
    tb.connect(src, probe)
    tb.connect(phy, blocks.null_sink(gr.sizeof_gr_complex))     # unused transmit half
    tb.msg_connect((phy, 'mac_out'), (sink, 'in'))

    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    print('sdr_rx: %d MHz, %s -> udp:%s:%s' % (mhz, args.file or args.device, host, port), flush=True)
    t0 = time.time()
    tb.start()
    last = t0
    eof_at = 0.0
    try:
        while not stop:
            time.sleep(0.2)
            # the hier block's idle transmit half never finishes, so end-of-file is detected here
            if total and src.nitems_written(0) >= total:
                eof_at = eof_at or time.time()
                if time.time() - eof_at > 1.5:          # let the decoder drain
                    break
            if args.stats and time.time() - last >= args.stats:
                last = time.time()
                print('stats frames=%d %.1f Msps %s' % (sink.count, probe.rate() / 1e6, sink.kinds), flush=True)
    finally:
        dt = (eof_at or time.time()) - t0
        tb.stop()
        tb.wait()
    print('done: %d frames in %.1f s  kinds=%s' % (sink.count, dt, sink.kinds))
    if total:
        print('file: %.2f s of signal, processed at %.2fx real time' % (total / samp_rate, total / samp_rate / dt))
    for ta, n in sorted(sink.transmitters.items(), key=lambda kv: -kv[1])[:10]:
        print('  transmitter %s  %d frames' % (ta, n))


if __name__ == '__main__':
    main()
