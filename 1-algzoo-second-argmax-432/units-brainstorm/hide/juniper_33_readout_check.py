"""Juniper, 2026-12-30 (angle 'run the explanation').  Why does the read-out rule of juniper_32 miss 4-6% of the answers?

Compares the rule's margin g_i(x_t) of each old input over the newest with the real one, (score of i - score of the newest)
at step t, in input units (divided by 61.8), by where x_t falls, and counts how often the remembered value has no
crossing.  Also the simplest read-out, on the remembered values AFTER the step: is the network's answer at step t the
input with the largest remembered value R[t, .], counting the newest (units.md says 98%)?
Output: juniper_33_readout_check.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U

d = np.load(HERE / "juniper_30_units_data.npz")
X, R, F, TOP, TH, ANS, XS, H = (d[k] for k in ("X", "R", "F", "TOP", "TH", "ANS", "XSTAR", "H"))
tb = np.load(HERE / "juniper_32_tables.npz")
beta, gain = tb["beta"], tb["gain"]
n = len(X)
idx = np.arange(n)
out = []
P = out.append
kinds = ["below the floor", "floor to runner-up", "runner-up to top", "above the top"]
for t in (5, 9):
    x = X[:, t]
    lev = np.column_stack([TH[:, t - 1], TOP[:, t - 1]])
    kd = np.select([x < F[:, t - 1], x < XS[:, t - 1], x < TOP[:, t - 1]], [0, 1, 2], 3)
    sc = H[:, t] @ U.T
    order = np.argsort(-X[:, :t], 1)
    M_ = X[idx, order[:, 0]]; S_ = X[idx, order[:, 1]]
    base = S_ > 0.2 * M_
    P(f"t = {t}: error of the rule's margin, (rule - real)/61.8 in units of M, by kind of x_t and age of the old input; 'nan' = share with no remembered value")
    for k in range(4):
        line = f"   {kinds[k]:20s}"
        for a in (1, 2, 3, 5, 7):
            i = t - a
            r = R[:, t - 1, i]
            g = -beta[a] * (x - r) + ((np.maximum(x[:, None] - lev, 0) - np.maximum(r[:, None] - lev, 0)) * gain[a]).sum(1)
            real = sc[:, 9 - a] - sc[:, 9]
            m = base & (kd == k)
            e = ((g - real) / 61.8 / M_)[m]
            line += f"  age {a}: rms {np.sqrt(np.nanmean(e ** 2)):.3f} nan {np.mean(~np.isfinite(r[m])):.3f}"
        P(line)
    # the simplest read-out: after the step
    Rt = R[:, t, :t + 1]
    best = np.nanargmax(np.where(np.isfinite(Rt), Rt, -99), 1)
    P(f"   answer at step t = input with the largest remembered value after the step: {np.mean(best[base] == ANS[base, t]):.4f} (S > 0.2 M);"
      f" when it is not: the network's answer has no remembered value in {np.mean(~np.isfinite(Rt[idx, ANS[:, t]])[base & (best != ANS[:, t])]):.3f}")
    # what is the remembered value of the newest input in state h_t, against x*?
    P(f"   share of states where the answer at t is an old input but x_t > x* of the state before: {np.mean((ANS[:, t] != t) & (x > XS[:, t - 1]) & (x < TOP[:, t - 1]) & base) / base.mean():.4f};"
      f" answer is the newest but x_t < x*: {np.mean((ANS[:, t] == t) & (x < XS[:, t - 1]) & base) / base.mean():.4f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_33_readout_check.txt").write_text(txt + "\n", encoding="utf-8")
