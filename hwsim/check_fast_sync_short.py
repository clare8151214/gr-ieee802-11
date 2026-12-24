#!/usr/bin/env python3
"""Check fast_sync_short against the chain of blocks it replaces.

Feeds the same samples to
    DC blocker -> delay / conjugate / multiply / moving averages / divide -> sync_short
and to fast_sync_short, and compares the output samples and the "wifi_start" tags.

    ./check_fast_sync_short.py                    synthetic input: has to match
    ./check_fast_sync_short.py capture.iq [secs]  a hackrf_transfer capture (int8 IQ): compares
                                                  frame starts and checks repeatability
"""
import sys

import numpy as np
import pmt
from gnuradio import blocks, gr
from gnuradio import filter as gr_filter
import ieee802_11

THRESHOLD, MIN_PLATEAU, DC_LENGTH = 0.56, 2, 32


def synthetic(n=2000000, seed=7):
    """Noise with a DC offset, plus bursts that start with a 16-sample pattern repeated ten times."""
    rng = np.random.default_rng(seed)
    x = (rng.normal(0, 0.02, n) + 1j * rng.normal(0, 0.02, n)).astype(np.complex64)
    x += np.complex64(0.05 - 0.03j)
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


def run(samples, fast):
    tb = gr.top_block()
    src = blocks.vector_source_c(samples, False)
    sink = blocks.vector_sink_c()
    if fast:
        tb.connect(src, ieee802_11.fast_sync_short(THRESHOLD, MIN_PLATEAU, DC_LENGTH, False, False), sink)
    else:
        dc = gr_filter.dc_blocker_cc(DC_LENGTH, False)
        delay = blocks.delay(gr.sizeof_gr_complex, 16)
        conj = blocks.conjugate_cc()
        mult = blocks.multiply_cc()
        avg_c = blocks.moving_average_cc(48, 1, 4000)
        mag = blocks.complex_to_mag()
        magsq = blocks.complex_to_mag_squared()
        avg_f = blocks.moving_average_ff(64, 1, 4000)
        div = blocks.divide_ff()
        short = ieee802_11.sync_short(THRESHOLD, MIN_PLATEAU, False, False)
        tb.connect(src, dc)
        tb.connect(dc, delay, conj, (mult, 1))
        tb.connect(dc, (mult, 0))
        tb.connect(mult, avg_c, mag, (div, 0))
        tb.connect(dc, magsq, avg_f, (div, 1))
        tb.connect(delay, (short, 0))
        tb.connect(avg_c, (short, 1))
        tb.connect(div, (short, 2))
        tb.connect(short, sink)
    tb.run()
    tags = [(t.offset, pmt.to_double(t.value)) for t in sink.tags() if pmt.symbol_to_string(t.key) == 'wifi_start']
    return np.array(sink.data(), dtype=np.complex64), tags


def compare(ref, ref_tags, new, new_tags, label, show=True):
    """Compare two (samples, tags) results; returns (frames, differing starts, worst sample error, worst freq error)."""
    ref_freq, new_freq = dict(ref_tags), dict(new_tags)
    common = sorted(set(ref_freq) & set(new_freq))
    frames = max(len(ref_freq), len(new_freq), 1)
    if show:
        for name, mine, other in (('reference chain', sorted(set(ref_freq) - set(new_freq)), sorted(set(new_freq) - set(ref_freq))),
                                  (label, sorted(set(new_freq) - set(ref_freq)), sorted(set(ref_freq) - set(new_freq)))):
            for at in mine[:3]:
                near = min(other, key=lambda v: abs(v - at)) - at if other else None
                print('  only in %s: frame at %d%s' % (
                    name, at, '' if near is None else ' (the other has one %+d samples away)' % near))

    # Compare the samples of every frame that starts, and ends, at the same place in both.
    def ends(tags, total):
        starts = sorted(tags)
        return dict(zip(starts, starts[1:] + [total]))
    ref_end, new_end = ends(ref_freq, len(ref)), ends(new_freq, len(new))
    worst = worst_freq = 0.0
    for at in common:
        if ref_end[at] != new_end[at]:
            continue
        a, b = ref[at:ref_end[at]], new[at:new_end[at]]
        # Both rotate the frame back by their own frequency estimate, and the estimates differ
        # a little (see main), which adds up over a long frame; undo that first.
        b = b * np.exp(1j * (new_freq[at] - ref_freq[at]) * np.arange(len(b)))
        rms = float(np.sqrt(np.mean(np.abs(a) ** 2))) or 1.0
        worst = max(worst, float(np.abs(a - b).max()) / rms)
        worst_freq = max(worst_freq, abs(ref_freq[at] - new_freq[at]))
    return frames, frames - len(common), worst, worst_freq


def main():
    capture = len(sys.argv) > 1
    if capture:
        secs = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
        raw = np.fromfile(sys.argv[1], dtype=np.int8, count=int(secs * 40e6)).astype(np.float32) / 128
        samples = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    else:
        samples = synthetic()
    ref, ref_tags = run(samples, False)
    new, new_tags = run(samples, True)
    print('input %d samples' % len(samples))
    print('reference chain: %d output samples, %d frames' % (len(ref), len(ref_tags)))
    print('fast_sync_short: %d output samples, %d frames' % (len(new), len(new_tags)))
    frames, differ, worst, worst_freq = compare(ref, ref_tags, new, new_tags, 'fast_sync_short', show=not capture)

    if not capture:
        # The two are not expected to match bit for bit: the reference chain keeps its running
        # sums and the rotation phase in single precision, fast_sync_short in double. That
        # moves the frequency estimate in the seventh digit and the phase late in a long frame
        # by up to about 1e-3 rad.
        print('frame starts that differ: %d of %d' % (differ, frames))
        print('largest frequency offset difference: %.1e rad/sample' % worst_freq)
        print('largest sample difference once that is allowed for: %.1e of the frame rms' % worst)
        ok = len(ref) == len(new) and differ == 0 and worst < 1e-2 and worst_freq < 2e-6
        print('RESULT: %s' % ('same frames, samples identical within rounding' if ok else 'DIFFERENT'))
        return 0 if ok else 1

    # On a real capture the reference chain is no yardstick for single frames. Its moving
    # averages are single-precision running sums that are restarted at every work call: after
    # a strong burst they are off by an amount that is large next to a weak signal, and by how
    # much depends on how the scheduler happened to chunk the stream. So it does not repeat
    # itself from run to run, which is measured here next to the comparison. fast_sync_short
    # has to repeat itself exactly. (Frames are matched by where they start in the output; a
    # start that moved in the input but not in the output is not seen.)
    again, again_tags = run(samples, False)
    _, ref_self, _, _ = compare(ref, ref_tags, again, again_tags, 'second run', show=False)
    twice, twice_tags = run(samples, True)
    repeatable = len(new) == len(twice) and new_tags == twice_tags and np.array_equal(new, twice)
    print('frame starts that differ, reference chain against fast_sync_short: %d of %d' % (differ, frames))
    print('frame starts that differ, reference chain against itself:          %d of %d' % (ref_self, frames))
    print('fast_sync_short run twice: %s' % ('identical output' if repeatable else 'DIFFERENT OUTPUT'))
    ok = repeatable and abs(len(ref_tags) - len(new_tags)) <= 0.1 * frames
    print('RESULT: %s' % ('consistent' if ok else 'DIFFERENT'))
    return 0 if ok else 1

if __name__ == '__main__':
    sys.exit(main())
