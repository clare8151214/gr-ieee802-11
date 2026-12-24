#!/usr/bin/env python3
"""Check fast_sync_short against the chain of blocks it replaces.

Feeds the same samples to
    [DC blocker ->] delay / conjugate / multiply / moving averages / divide -> sync_short
and to fast_sync_short, and compares the "wifi_start" tags and the output samples.

    ./check_fast_sync_short.py                    synthetic input: has to match
    ./check_fast_sync_short.py capture.iq [secs]  a hackrf_transfer capture (int8 IQ): compares
                                                  frame starts and checks repeatability

Two cases on synthetic input:
  dc_length 0   no DC handling. Frame starts and samples have to be those of the plain chain.
  dc_length 32  Frame starts have to be those of the chain behind a DC blocker. The samples
                are not meant to be the same: the chain passes on what came out of the DC
                blocker, fast_sync_short passes on the input with only its DC taken off. What
                is checked is that the two differ by low-frequency content and nothing else.
"""
import sys

import numpy as np
import pmt
from gnuradio import blocks, gr
from gnuradio import filter as gr_filter
import ieee802_11

THRESHOLD, MIN_PLATEAU = 0.56, 2


def synthetic(n=2000000, seed=7, dc=0.05 - 0.03j):
    """Noise with a DC offset, plus bursts that start with a 16-sample pattern repeated ten times."""
    rng = np.random.default_rng(seed)
    x = (rng.normal(0, 0.02, n) + 1j * rng.normal(0, 0.02, n)).astype(np.complex64)
    x += np.complex64(dc)
    pos = 5000
    while pos < n - 60000:
        amp = 10 ** rng.uniform(-1.5, -0.3)
        short = np.tile(rng.normal(0, 1, 16) + 1j * rng.normal(0, 1, 16), 10)
        nbody = int(rng.integers(400, 50000))
        body = rng.normal(0, 1, nbody) + 1j * rng.normal(0, 1, nbody)
        burst = np.concatenate((short, body)) * amp / np.sqrt(2)
        burst *= np.exp(2j * np.pi * rng.uniform(-2e-3, 2e-3) * np.arange(len(burst)))
        x[pos:pos + len(burst)] += burst.astype(np.complex64)
        pos += len(burst) + int(rng.integers(50, 30000))
    return x


def run(samples, fast, dc_length):
    tb = gr.top_block()
    src = blocks.vector_source_c(samples, False)
    sink = blocks.vector_sink_c()
    if fast:
        tb.connect(src, ieee802_11.fast_sync_short(THRESHOLD, MIN_PLATEAU, dc_length, False, False), sink)
    else:
        head = src
        if dc_length:
            head = gr_filter.dc_blocker_cc(dc_length, False)
            tb.connect(src, head)
        delay = blocks.delay(gr.sizeof_gr_complex, 16)
        conj = blocks.conjugate_cc()
        mult = blocks.multiply_cc()
        avg_c = blocks.moving_average_cc(48, 1, 4000)
        mag = blocks.complex_to_mag()
        magsq = blocks.complex_to_mag_squared()
        avg_f = blocks.moving_average_ff(64, 1, 4000)
        div = blocks.divide_ff()
        short = ieee802_11.sync_short(THRESHOLD, MIN_PLATEAU, False, False)
        tb.connect(head, delay, conj, (mult, 1))
        tb.connect(head, (mult, 0))
        tb.connect(mult, avg_c, mag, (div, 0))
        tb.connect(head, magsq, avg_f, (div, 1))
        tb.connect(delay, (short, 0))
        tb.connect(avg_c, (short, 1))
        tb.connect(div, (short, 2))
        tb.connect(short, sink)
    tb.run()
    tags = [(t.offset, pmt.to_double(t.value)) for t in sink.tags() if pmt.symbol_to_string(t.key) == 'wifi_start']
    return np.array(sink.data(), dtype=np.complex64), tags


def compare(ref, ref_tags, new, new_tags):
    """Frames, differing starts, and over the frames that start and end at the same place in both:
    the largest frequency offset difference, the largest sample difference (as a share of the frame
    rms, with each frame's own rotation undone first) and how fast that difference varies."""
    ref_freq, new_freq = dict(ref_tags), dict(new_tags)
    common = sorted(set(ref_freq) & set(new_freq))
    frames = max(len(ref_freq), len(new_freq), 1)

    def ends(tags, total):
        starts = sorted(tags)
        return dict(zip(starts, starts[1:] + [total]))
    ref_end, new_end = ends(ref_freq, len(ref)), ends(new_freq, len(new))
    worst = worst_freq = roughest = 0.0
    for at in common:
        if ref_end[at] != new_end[at] or ref_end[at] - at < 64:
            continue
        k = np.arange(ref_end[at] - at)
        a = ref[at:ref_end[at]] * np.exp(1j * ref_freq[at] * k)
        b = new[at:new_end[at]] * np.exp(1j * new_freq[at] * k)
        rms = float(np.sqrt(np.mean(np.abs(a) ** 2))) or 1.0
        d = a - b
        worst = max(worst, float(np.abs(d).max()) / rms)
        worst_freq = max(worst_freq, abs(ref_freq[at] - new_freq[at]))
        energy = float(np.sum(np.abs(d) ** 2))
        if energy > 1e-9 * rms * rms * len(d):
            roughest = max(roughest, float(np.sum(np.abs(np.diff(d)) ** 2)) / energy)
    return frames, frames - len(common), worst_freq, worst, roughest


def check_synthetic(dc_length):
    samples = synthetic(dc=(0.05 - 0.03j) if dc_length else 0)
    ref, ref_tags = run(samples, False, dc_length)
    new, new_tags = run(samples, True, dc_length)
    frames, differ, worst_freq, worst, roughest = compare(ref, ref_tags, new, new_tags)
    print('dc_length %d: chain %d frames / %d samples, fast_sync_short %d frames / %d samples' % (
        dc_length, len(ref_tags), len(ref), len(new_tags), len(new)))
    print('  frame starts that differ: %d of %d' % (differ, frames))
    # The chain keeps its running sums and the rotation phase in single precision, fast_sync_short
    # in double: the frequency estimate moves in the seventh digit and the phase late in a long
    # frame by up to about 1e-3 rad.
    print('  largest frequency offset difference: %.1e rad/sample' % worst_freq)
    ok = len(ref) == len(new) and differ == 0 and worst_freq < 2e-6
    if dc_length == 0:
        print('  largest sample difference: %.1e of the frame rms' % worst)
        ok = ok and worst < 1e-2
    else:
        # What the chain's DC blocker removed and fast_sync_short left in is a moving average of
        # the input: slow. Its sample-to-sample change carries a small share of its energy.
        print('  samples differ by up to %.2f of the frame rms; share of that difference that changes'
              ' from one sample to the next: %.3f' % (worst, roughest))
        ok = ok and 0 < roughest < 0.05
    return ok


def check_capture(path, secs, dc_length=32):
    # On a real capture the chain is no yardstick for single frames. Its moving averages are
    # single-precision running sums that are restarted at every work call: after a strong burst
    # they are off by an amount that is large next to a weak signal, and by how much depends on how
    # the scheduler happened to chunk the stream. So it does not repeat itself from run to run,
    # which is measured here next to the comparison. fast_sync_short has to repeat itself exactly.
    # (Frames are matched by where they start in the output; a start that moved in the input but
    # not in the output is not seen.)
    raw = np.fromfile(path, dtype=np.int8, count=int(secs * 40e6)).astype(np.float32) / 128
    samples = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    ref, ref_tags = run(samples, False, dc_length)
    new, new_tags = run(samples, True, dc_length)
    again, again_tags = run(samples, False, dc_length)
    twice, twice_tags = run(samples, True, dc_length)
    frames, differ = compare(ref, ref_tags, new, new_tags)[:2]
    ref_self = compare(ref, ref_tags, again, again_tags)[1]
    repeatable = len(new) == len(twice) and new_tags == twice_tags and np.array_equal(new, twice)
    print('input %d samples, dc_length %d' % (len(samples), dc_length))
    print('chain: %d frames / %d samples; fast_sync_short: %d frames / %d samples' % (
        len(ref_tags), len(ref), len(new_tags), len(new)))
    print('frame starts that differ, chain against fast_sync_short: %d of %d' % (differ, frames))
    print('frame starts that differ, chain against itself:          %d of %d' % (ref_self, frames))
    print('fast_sync_short run twice: %s' % ('identical output' if repeatable else 'DIFFERENT OUTPUT'))
    return repeatable and abs(len(ref_tags) - len(new_tags)) <= 0.1 * frames


def main():
    if len(sys.argv) > 1:
        ok = check_capture(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
        print('RESULT: %s' % ('consistent' if ok else 'DIFFERENT'))
    else:
        results = [check_synthetic(0), check_synthetic(32)]
        ok = all(results)
        print('RESULT: %s' % ('as expected' if ok else 'DIFFERENT'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
