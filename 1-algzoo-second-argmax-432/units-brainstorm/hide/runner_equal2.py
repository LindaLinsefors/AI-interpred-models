"""Runner, 2026-12-30 (units brainstorm, round 2). What is held fixed in a slice, and what floats?

For every zero-one history with 2+ marks whose last input is 0: level of the marked entries, of the newest entry (x = 0) and of
the unmarked older entries.  Then let the next input be a mark: is the new mark level with the old ones at once, and 1, 2, 3
steps later?  Guess: marks - newest = 57.2 (what an input of 1 adds to its own score) in every set; the unmarked ones float.
Then what tells neuron 5 how strong to write: its pulse against the bonus the older marks have at that moment.
Output: runner_equal2.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

step = lambda h, x: np.maximum(x * w + h @ W.T, 0)
rows = []
for L in range(2, 8):                                                    # histories of length L, then a 0 (state read), or a mark
    bits = ((np.arange(2 ** L)[:, None] >> np.arange(L)) & 1).astype(float)
    h = np.zeros((2 ** L, 16))
    for t in range(L):
        h = step(h, bits[:, [t]])
    h0 = step(h, 0.0); ages = np.arange(1, L + 1); mk = bits[:, ::-1].astype(bool)          # mk[:, a-1]: input of age a (after the 0)
    s0 = h0 @ U[::-1].T
    n = mk.sum(1)
    h1 = step(h, 1.0); s1 = h1 @ U[::-1].T
    h2 = step(h1, 0.0); s2 = h2 @ U[::-1].T; h3 = step(h2, 0.0); s3 = h3 @ U[::-1].T
    for q in np.flatnonzero(n >= 1):
        m = np.flatnonzero(mk[q]) + 1; un = np.flatnonzero(~mk[q]) + 1
        rows.append([L, n[q], s0[q, m].mean() - s0[q, 0], (s0[q, m].mean() - s0[q, un].mean()) if len(un) else np.nan, s0[q, m].std(),
                     s1[q, 0] - s1[q, m].mean(), s2[q, 1] - s2[q, m + 1].mean(), (s3[q, 2] - s3[q, m + 2].mean()) if L < 8 else np.nan,
                     h2[q, 5], (s2[q, m + 1].mean() - s2[q, un + 1].mean()) if len(un) else np.nan])
D = np.array(rows)
out = ["histories of length 2..7, then one more input; every history the same weight; mean (sd over histories)",
       "  marks | marks - newest entry (x = 0) | marks - unmarked older entries | spread among marks || new mark - old marks: at once      1 step later    2 steps later | neuron 5's pulse"]
for k in range(1, 7):
    d = D[D[:, 1] == k]; f = lambda c: f"{np.nanmean(d[:, c]):+6.1f} ({np.nanstd(d[:, c]):4.1f})"
    out.append(f"    {k}   |     {f(2)}            |       {f(3)}            |      {np.nanmean(d[:, 4]):4.1f}          ||        {f(5)}       {f(6)}     {f(7)}  |  {f(8)}")
d = D[D[:, 1] >= 2]; ok = ~np.isnan(d[:, 9])
out += ["", f"sets with 2+ marks: neuron 5's pulse for the new mark against the bonus the old marks have one step later: correlation {np.corrcoef(d[ok, 8], d[ok, 9])[0, 1]:.2f}; "
        f"pulse = {np.polyfit(d[ok, 9], d[ok, 8], 1)[0]:.3f} x bonus {np.polyfit(d[ok, 9], d[ok, 8], 1)[1]:+.2f};  (one unit of pulse is worth {1 / np.polyfit(d[ok, 9], d[ok, 8], 1)[0]:.1f} of bonus by this line)"]
txt = "\n".join(out)
print(txt)
(HERE / "runner_equal2.txt").write_text(txt + "\n", encoding="utf-8")
