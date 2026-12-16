"""Juniper, 2026-12-14.  Linda's question on the summary: M appears without a plus sign in the clock and runner lines.

What do the level, runner and clock coordinates hold when the maximum so far is negative (no positive input yet)?
States h_t at t = 2..9 of N(0,1) sequences, split by the sign of M_t and S_t.  Coordinates in units of w_4.
Printed per group: median of |coordinate| / |M_t|, and of |coordinate| itself.
Output: negative_max_check.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, W, w                                # noqa: E402
from modes import LEFT                                      # noqa: E402

ORD = np.array(ORD); w4 = w[4]
rng = np.random.default_rng(1230)
n = 400_000
X = rng.standard_normal((n, 10))
h = np.zeros((n, 16))
rows = {"M_t < 0 (no positive input yet)": [], "M_t > 0, S_t < 0 (one positive input)": [], "M_t > 0, S_t > 0": []}
for t in range(10):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    if t < 2:
        continue
    srt = np.sort(X[:, :t + 1], 1)
    M, S = srt[:, -1], srt[:, -2]
    aM = t - np.argmax(X[:, :t + 1], 1)
    z = {k: (h[:, ORD] @ LEFT[k]) / w4 for k in ("level", "runner", "clock")}
    for name, g in zip(rows, (M < 0, (M > 0) & (S < 0), (M > 0) & (S > 0))):
        g = g & (aM >= 2)                                   # maximum at least two steps old, so the laws apply
        rows[name].append(np.column_stack([np.abs(M[g])] + [np.abs(z[k][g]) for k in ("level", "runner", "clock")]))
out = ["states at t = 2..9 with the maximum at least two steps old; coordinates in units of w_4 (seed 1230)",
       f"{'group':40s}{'states':>9s}{'median |M_t|':>14s}   median of |coordinate| / |M_t|: level, runner, clock"]
for name, r in rows.items():
    a = np.concatenate(r)
    out.append(f"{name:40s}{len(a):9d}{np.median(a[:, 0]):14.3f}   " + "  ".join(f"{np.median(a[:, i] / a[:, 0]):7.3f}" for i in (1, 2, 3)))
txt = "\n".join(out)
print(txt)
(HERE / "negative_max_check.txt").write_text(txt + "\n", encoding="utf-8")
