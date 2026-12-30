"""Juniper, 2026-12-30.  Recomputation of Runner's 'the wave is stored twice' (page_two_copies.txt) on events as they occur.

Runner (calm states after 6 inputs, a larger input put in by hand, then zeros): within a state, the deficits follow the
ceiling's wave over the old places with slope 0.99, so the wave cancels in the remembered values.  One step after a larger
input the ceiling's slope on the old wave is -0.10 and the deficits' 1.01; the remembered values have changed by -1.1 times
the wave, and still have 2 and 3 steps later.
Here: natural sequences, steps where x_(t+1) is a new maximum and all four comparators are off.  Old places 1 to 5 steps old
in the state before, other than the old maximum's.  Wave = ceiling minus its mean over those places (per state).  Slopes by
least squares over all states of the within-state deviations.  For 2 steps after, only where the next input is below the floor.
Guess written before running (17:17): deficits before 0.9 to 1.0; one step after, ceiling -0.3 to 0.1 and deficits 0.8 to 1.0;
change of the remembered value -0.9 to -1.2 at one and at two steps.
Output: juniper_54_two_copies.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, step, w

BELT = [0, 3, 10, 11, 12, 13, 14, 15, 2]
COMP = [7, 1, 6, 8]
d_ = np.load(HERE / "juniper_30_units_data.npz")
X, H, TH, TOP, F = (d_[k] for k in ("X", "H", "TH", "TOP", "F"))
n = len(X); idx = np.arange(n)
zero = np.zeros(n)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])


def parts(t):
    """ceiling, deficit and remembered value of every old place 0..t of state t (read after one more input of 0)."""
    h1 = step(H[:, t], zero)
    C = np.full((n, 10), np.nan); D = C.copy()
    for i in range(t + 1):
        a = t - i + 1
        if a > 9:
            continue
        dU = (U[9 - a] - U[9]) / beta[a]
        C[:, i] = h1[:, COMP] @ dU[COMP]
        D[:, i] = -(h1[:, BELT] @ dU[BELT] + h1[:, [4, 5, 9]] @ dU[[4, 5, 9]])
    return C, D, C - D


acc = {}


def add(key, y, A, g):
    """Within-state deviations of y on the wave A over the selected places (mask g, n x 10)."""
    m = g.sum(1)
    use = m >= 3
    yd = np.where(g, y, 0.0); Ad = np.where(g, A, 0.0)
    yd = np.where(g, y - (yd.sum(1) / np.maximum(m, 1))[:, None], 0.0)[use]
    Ad = np.where(g, A - (Ad.sum(1) / np.maximum(m, 1))[:, None], 0.0)[use]
    v = acc.setdefault(key, np.zeros(3))
    v += [np.sum(yd * Ad), np.sum(Ad * Ad), use.sum()]


for t in range(4, 8):
    C0, D0, r0 = parts(t)
    C1, D1, r1 = parts(t + 1)
    C2, D2, r2 = parts(t + 2)
    x = X[:, t + 1]
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    for name, ev in (("a new maximum, all four comparators off", (x > M) & (x[:, None] > TH[:, t]).all(1) & (x > TOP[:, t])),
                     ("control: an input below the floor", x < F[:, t])):
        ev = ev & (S > 0.2 * M)
        g = np.zeros((n, 10), bool)
        for i in range(t - 5, t):                                   # 1 to 5 steps old in the state before
            if i >= 0:
                g[:, i] = ev & (i != pM)
        A = C0
        add((name, "0 before: deficit"), D0, A, g); add((name, "0 before: remembered value"), r0, A, g)
        add((name, "1 one step after: ceiling"), C1, A, g); add((name, "1 one step after: deficit"), D1, A, g); add((name, "1 one step after: change of the remembered value"), r1 - r0, A, g)
        g2 = g & (X[:, t + 2] < F[:, t + 1])[:, None]
        add((name, "2 two steps after (next input below the floor): ceiling"), C2, A, g2); add((name, "2 two steps after (next input below the floor): deficit"), D2, A, g2)
        add((name, "2 two steps after (next input below the floor): change of the remembered value"), r2 - r0, A, g2)
out = ["slope on the wave of the ceiling before the event (within-state deviations over old places 1 to 5 steps old, other than the old maximum's)"]
for name in ("a new maximum, all four comparators off", "control: an input below the floor"):
    out.append(f"   {name}")
    for key in sorted(k for k in acc if k[0] == name):
        v = acc[key]
        out.append(f"      {key[1][2:]:75s} {v[0] / v[1]:+.2f}   ({int(v[2])} states)")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_54_two_copies.txt").write_text(txt + "\n", encoding="utf-8")
