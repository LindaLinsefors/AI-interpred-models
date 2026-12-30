"""Juniper, 2026-12-30 (angle 'run the explanation').  Is the drift at quiet steps the tail of earlier events?

juniper_32: at a step with a low input (below the floor) the remembered values still change, by 0.03 M (runner-up) to
0.07 M (maximum, others) rms, and the rules say 'stays'.  Candidate rule: an event is written over three steps
(comparators at once, neurons 5 and 9 one step later, neuron 0 two steps later), so a quiet step right after an event
still carries marks.  Test: at quiet steps, regress the change of an old input's remembered value on
   the kicks of x_(t-1) (four comparators, neuron 4, and how far it was above the floor), the same for x_(t-2), and x_t itself,
one fit per age, and see how much of the change is left.
Guess written before running: the kicks of the two earlier inputs explain more than half of the variance of the changes
at quiet steps for ages 2 to 5; x_t itself explains under 10%.
Output: juniper_36_delayed.txt
"""
import sys

import numpy as np

from juniper_levels import HERE

d = np.load(HERE / "juniper_30_units_data.npz")
X, V, F, TOP, TH = (d[k] for k in ("X", "V", "F", "TOP", "TH"))
n = len(X)
out = []
P = out.append


def kicks(t):
    """Kicks of x_t against the levels before it: comparators 7, 1, 6, 8, neuron 4, and height above the floor."""
    x = X[:, t]
    return np.column_stack([np.maximum(x[:, None] - TH[:, t - 1], 0), np.maximum(x - TOP[:, t - 1], 0), np.maximum(x - F[:, t - 1], 0)])


P(f"{n} sequences, steps t = 4..9 with x_t below the floor.  Change of the remembered value of an input a steps old; variance left (against 'no change'), rms in units of the running maximum")
P("   age   cases    rms    | left by: kicks of x_(t-1) | + kicks of x_(t-2) | + x_t | x_t alone | quiet for three steps: cases, rms")
tabs = {}
for a in range(2, 9):
    ys, A1, A2, xs, Ms, q3 = [], [], [], [], [], []
    for t in range(max(4, a), 10):
        i = t - a
        quiet = X[:, t] < F[:, t - 1]
        y = V[:, t, i] - V[:, t - 1, i]
        M_ = X[:, :t].max(1)
        k1, k2 = kicks(t - 1), kicks(t - 2)
        ok = quiet & np.isfinite(y) & np.isfinite(k1).all(1) & np.isfinite(k2).all(1) & (M_ > 0) & (np.sort(X[:, :t], 1)[:, -2] > 0.2 * M_)
        ys.append((y / M_)[ok]); A1.append((k1 / M_[:, None])[ok]); A2.append((k2 / M_[:, None])[ok]); xs.append((X[:, t] / M_)[ok])
        q3.append(((k1.max(1) == 0) & (k2.max(1) == 0))[ok])
    y, k1, k2, x = np.concatenate(ys), np.vstack(A1), np.vstack(A2), np.concatenate(xs)[:, None]
    q3 = np.concatenate(q3)
    tot = np.sum(y ** 2)
    res = []
    for Xd in (k1, np.hstack([k1, k2]), np.hstack([k1, k2, x, np.minimum(x, 0)]), np.hstack([x, np.minimum(x, 0)])):
        b = np.linalg.lstsq(Xd, y, rcond=None)[0]
        res.append(np.sum((y - Xd @ b) ** 2) / tot)
    tabs[a] = np.linalg.lstsq(np.hstack([k1, k2]), y, rcond=None)[0]
    full = np.linalg.lstsq(np.hstack([k1, k2, x, np.minimum(x, 0)]), y, rcond=None)[0]
    np.save(HERE / f"juniper_36_delayed_full_age{a}.npy", full)
    P(f"   {a:3d} {len(y):7d}  {np.sqrt(tot / len(y)):.3f}   |        {res[0]:.3f}             |      {res[1]:.3f}         | {res[2]:.3f} |   {res[3]:.3f}   | {q3.sum():7d}, {np.sqrt(np.mean(y[q3] ** 2)):.3f}")
P("fitted marks one step late (rows: age 2..8; columns: comparators 7, 1, 6, 8, neuron 4, above the floor) and two steps late")
for a, b in tabs.items():
    P(f"   age {a}:  " + " ".join(f"{v:+6.2f}" for v in b[:6]) + "   |   " + " ".join(f"{v:+6.2f}" for v in b[6:]))
np.save(HERE / "juniper_36_delayed_fitted.npy", np.array([tabs[a] for a in range(2, 9)]))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_36_delayed.txt").write_text(txt + "\n", encoding="utf-8")
