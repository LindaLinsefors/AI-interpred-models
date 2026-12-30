"""Juniper, 2026-12-30 (units brainstorm).  What do the comparators and neuron 4 need from the belt?

juniper_21 showed (weights only) that each threshold reads the belt's eight places (inputs 2..9 steps old, in score
coordinates G = U[9 - age, belt]) with nearly equal negative weights: about -0.1 to -0.2 per unit of remembered value on
each place.  Test: replace what rows 1, 6, 7, 8, 4 (and 2) read from the belt by
   uniform      the same weight on every place (the row's mean): they see only the SUM of the eight places
   wave         the row's best fit by a constant and one wave of 42.75 degrees per place (3 numbers per row)
   rest         the row minus its mean: everything but the sum
Guess written before running: 'uniform' gives 0.75 (well above the 0.54 of seeing nothing, below the network's 0.953);
'wave' gives 0.90 or more.  If 'uniform' is near 0.95, the core needs one number from the belt: the sum of the places.
Output: juniper_22_belt_sum.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, sample, w

BELT = [0, 3, 10, 11, 12, 13, 14, 15]
G = U[[9 - a for a in range(2, 10)]][:, BELT]
Ginv = np.linalg.inv(G)
ages = np.arange(2, 10)
basis = np.column_stack([np.ones(8), np.cos(np.radians(42.75) * ages), np.sin(np.radians(42.75) * ages)])
n = 100_000
X = sample(n, seed=1252)
truth = np.argsort(X, 1)[:, -2]


def run(Wm):
    h = np.zeros((n, 16))
    for k in range(10):
        h = np.maximum(h @ Wm.T + X[:, k, None] * w, 0)
    return (h @ U.T).argmax(1)


def arm(rows, kind):
    Wm = W.copy()
    for r in rows:
        c = W[r, BELT] @ Ginv                      # the row's weights on the eight places
        if kind == "uniform":
            c2 = np.full(8, c.mean())
        elif kind == "wave":
            c2 = basis @ np.linalg.lstsq(basis, c, rcond=None)[0]
        elif kind == "rest":
            c2 = c - c.mean()
        elif kind == "nothing":
            c2 = np.zeros(8)
        Wm[r, BELT] = c2 @ G
    return Wm


base = run(W)
out = [f"{n} N(0,1) sequences: accuracy | share of answers that differ from the network's.  Network: {np.mean(base == truth):.3f}"]
for label, rows in (("1, 6, 7, 8, 4", [1, 6, 7, 8, 4]), ("1, 6, 7, 8, 4, 2", [1, 6, 7, 8, 4, 2]), ("4 alone", [4]), ("1, 6, 7, 8", [1, 6, 7, 8])):
    for kind in ("nothing", "uniform", "wave", "rest"):
        ans = run(arm(rows, kind))
        out.append(f"   rows {label:18s} read from the belt: {kind:8s} {np.mean(ans == truth):.3f} | {np.mean(ans != base):.3f}")
out.append("the rows' weights on the places 2..9 steps old, in units of threshold per unit of remembered value, and the share of their squared length that is the mean | mean + wave:")
for r in (4, 7, 6, 8, 1):
    c = (-W[r, BELT] / w[r]) @ Ginv * 61.8
    fit = basis @ np.linalg.lstsq(basis, c, rcond=None)[0]
    out.append(f"   neuron {r}: " + " ".join(f"{v:+.3f}" for v in c) + f"   {8 * c.mean() ** 2 / (c @ c):.2f} | {(fit @ fit) / (c @ c):.2f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_22_belt_sum.txt").write_text(txt + "\n", encoding="utf-8")
