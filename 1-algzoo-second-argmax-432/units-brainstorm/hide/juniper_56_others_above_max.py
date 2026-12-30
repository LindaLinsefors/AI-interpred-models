"""Juniper, 2026-12-30.  Check of one sentence in what_it_remembers.md section 1 (version of 17:20): 'The other old inputs
are only kept lower than those two.'  How often is some other old input remembered ABOVE the maximum (which stands at about
S - 0.13 M)?  States of steps 3..9, S > 0.2 M, inputs at least one step old; and the calm subset (top two at least 2 steps old).
Guess written before running: in more than a quarter of the states.
Output: juniper_56_others_above_max.txt
"""
import sys
import numpy as np
from juniper_levels import HERE

d = np.load(HERE / "juniper_30_units_data.npz")
X, V = d["X"], d["V"]
n = len(X); idx = np.arange(n)
acc = {"all states": np.zeros(4), "calm (maximum and runner-up at least 2 steps old)": np.zeros(4)}
for t in range(3, 10):
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    v = V[:, t, :t + 1].copy()
    rM, rS = v[idx, pM], v[idx, pS]
    v[idx, pM] = -np.inf; v[idx, pS] = -np.inf
    v[~np.isfinite(v)] = -np.inf
    best = v.max(1)
    ok = (S > 0.2 * M) & np.isfinite(rM) & np.isfinite(rS)
    for name, g in (("all states", ok), ("calm (maximum and runner-up at least 2 steps old)", ok & (np.maximum(pM, pS) <= t - 2))):
        acc[name] += [np.sum(best[g] > rM[g]), np.sum(best[g] > rS[g]), np.sum(rM[g] > rS[g]), g.sum()]
out = ["share of states in which the largest remembered value among the OTHER old inputs is above the maximum's | above the runner-up's;  and the maximum's above the runner-up's"]
for name, v in acc.items():
    out.append(f"   {name:52s}: {v[0] / v[3]:.3f} | {v[1] / v[3]:.3f};  {v[2] / v[3]:.3f}   ({int(v[3])} states)")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_56_others_above_max.txt").write_text(txt + "\n", encoding="utf-8")
