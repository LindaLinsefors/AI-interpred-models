"""Juniper, 2026-12-30 (angle 'run the explanation').  The release wave: one table by two ages, nothing fitted.

When x_t passes all four comparators and neuron 4, the mark rule of juniper_31 with the thresholds of equation (2) gives,
for an old input of age a_i, a change of its remembered value of
      (M - S) Rw(a_i, a_M),     Rw(a_i, a_M) = - sum_n K_n(a_i) p_n(a_M),   n = comparators 7, 1, 6, 8 and neuron 4,
because the five K_n(a) add up to nearly zero at every age, so that x_t and S drop out.  K from the weights (one linear
step), p from one run on a single 1.  Compared here with the measured change per unit of lead at steps with a new maximum.
Guess written before running: Rw is within 0.15 of 1 on its diagonal (the old maximum itself), and correlates above 0.9
with the measured table over all cells with at least 200 cases.
Output: juniper_39_release_wave.txt
"""
import sys

import numpy as np

from juniper_levels import HERE

tb = np.load(HERE / "juniper_32_tables.npz")
KA, PL = tb["KA"], tb["PL"]
d = np.load(HERE / "juniper_30_units_data.npz")
X, V, TOP = d["X"], d["V"], d["TOP"]
n = len(X)
idx = np.arange(n)
Rw = np.array([[-(KA[:, ai] @ PL[:, aM - 1]) for aM in range(1, 9)] for ai in range(1, 9)])      # rows a_i = 1..8, columns a_M = 1..8
num = np.zeros((8, 8)); den = np.zeros((8, 8)); cnt = np.zeros((8, 8), int)
for t in range(3, 10):
    order = np.argsort(-X[:, :t], 1)
    M_, S_ = X[idx, order[:, 0]], np.maximum(X[idx, order[:, 1]], 0)
    aM = t - order[:, 0]
    ev = (X[:, t] > M_) & (M_ - S_ > 0.2 * M_) & (S_ > 0.2 * M_) & (aM <= 8)
    for i in range(max(0, t - 8), t):
        ai = t - i
        y = V[:, t, i] - V[:, t - 1, i]
        g = ev & np.isfinite(y)
        np.add.at(num, (ai - 1, aM[g] - 1), y[g] * (M_ - S_)[g])
        np.add.at(den, (ai - 1, aM[g] - 1), (M_ - S_)[g] ** 2)
        np.add.at(cnt, (ai - 1, aM[g] - 1), 1)
meas = num / np.maximum(den, 1e-12)
out = ["Release wave per unit of lead, Rw(a_i, a_M): rows = age of the old input, columns = age of the old maximum (both 1..8, at the step of the new maximum)",
       "from the weights and the lone-1 thresholds (nothing fitted):"]
for r in range(8):
    out.append(f"   a_i = {r + 1}: " + " ".join(f"{v:+6.2f}" for v in Rw[r]))
out.append("measured (least-squares slope of the change on the lead M - S; new maximum above the old one, lead and S above 0.2 M):")
for r in range(8):
    out.append(f"   a_i = {r + 1}: " + " ".join(f"{v:+6.2f}" if c >= 200 else "     ." for v, c in zip(meas[r], cnt[r])))
m = cnt >= 200
out.append(f"cells with at least 200 cases: {m.sum()}; correlation {np.corrcoef(Rw[m], meas[m])[0, 1]:+.3f}; rms difference {np.sqrt(np.mean((Rw[m] - meas[m]) ** 2)):.2f} (measured cells: rms {np.sqrt(np.mean(meas[m] ** 2)):.2f})")
out.append("diagonal (the old maximum itself), ages 1..8: predicted " + " ".join(f"{Rw[k, k]:+.2f}" for k in range(8)) + "; measured " + " ".join(f"{meas[k, k]:+.2f}" for k in range(8)))
out.append("the five K_n(a) added up, ages 1..8 (what multiplies x_t and S): " + " ".join(f"{v:+.2f}" for v in KA[:, 1:].sum(0)))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_39_release_wave.txt").write_text(txt + "\n", encoding="utf-8")
