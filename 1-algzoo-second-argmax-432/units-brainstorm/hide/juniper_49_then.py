"""Juniper, 2026-12-30.  'Now' and 'then' as two readings of one pair of lists: ceiling and deficit.

juniper_48: remembered value of an old input = ceiling - deficit, exactly, where
   ceiling = the comparators' part of its place's score (a mix of their four thresholds, weights adding up to 1),
   deficit = minus the part held by the belt (neurons 0, 3, 10-15, 2) and the pulse neurons 5, 9.
The belt does not read the current input (its input weights are near 0), so the deficits are fixed before the next input comes.
If the next input x is above all four thresholds, the comparators are all off and the score of old input i against the newest is
        - beta deficit_i  +  c_4(a_i) (x - top)        (c_4 = neuron 4's pulse, 55-58 points per unit, nearly the same for all i).
So: for a low next input the network names the largest (ceiling - deficit); for a next input above all thresholds it should name
the SMALLEST DEFICIT.  Test on the steps where x_(t+1) is a new maximum.
Guesses written before running (16:13): the network names the old input with the smallest deficit in at least 95% of the steps
where all four comparators are off, and that input is the old maximum in at least 95%.  Control: the input with the largest
remembered value (what it would name after a low input) is named in under 10%.
Output: juniper_49_then.txt
"""
import os
import sys

import numpy as np

from juniper_levels import HERE, U, step, w

BELT = [0, 3, 10, 11, 12, 13, 14, 15, 2]
COMP = [7, 1, 6, 8]
TAG = os.environ.get("JUNIPER_DATA", "")                     # "_seed1301" for the second sample
d = np.load(HERE / f"juniper_30_units_data{TAG}.npz")
X, H, V, TH, TOP, ANS = d["X"], d["H"], d["V"], d["TH"], d["TOP"], d["ANS"]
n = len(X)
zero = np.zeros(n)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
acc = {k: np.zeros(4) for k in ("all new maxima", "all four comparators off", "not all four off")}
by_age = np.zeros((9, 3))
for t in range(3, 9):
    h1 = step(H[:, t], zero)
    x = X[:, t + 1]
    Mt = X[:, :t + 1].max(1)
    St = np.sort(X[:, :t + 1], 1)[:, -2]
    pM = X[:, :t + 1].argmax(1)
    deficit = np.full((n, t + 1), np.nan)
    for i in range(t + 1):
        a = t - i + 1                                         # age at step t+1
        dU = (U[9 - a] - U[9]) / beta[a]
        deficit[:, i] = -(h1[:, BELT] @ dU[BELT] + h1[:, [5, 9]] @ dU[[5, 9]])
    low = deficit.argmin(1)
    big = np.nanargmax(np.where(np.isfinite(V[:, t, :t + 1]), V[:, t, :t + 1], -np.inf), 1)
    ans = ANS[:, t + 1]
    newmax = (x > Mt) & (St > 0.2 * Mt)
    alloff = newmax & (x[:, None] > TH[:, t]).all(1) & (x > TOP[:, t])
    for name, g in (("all new maxima", newmax), ("all four comparators off", alloff), ("not all four off", newmax & ~alloff)):
        acc[name] += [np.sum(ans[g] == low[g]), np.sum(ans[g] == pM[g]), np.sum(low[g] == pM[g]), g.sum()]
    for a in range(9):
        g = alloff & (t - pM == a)
        by_age[a] += [np.sum(ans[g] == low[g]), np.sum(ans[g] == big[g]), g.sum()]
out = ["Steps t+1 = 4..9 at which x_(t+1) is a new maximum (runner-up before it above 0.2 of the maximum).",
       "   which steps                 |  number | network names the smallest deficit | network names the old maximum (right answer) | smallest deficit is the old maximum"]
for name, v in acc.items():
    out.append(f"   {name:27s} | {int(v[3]):7d} | {v[0] / v[3]:.3f}                              | {v[1] / v[3]:.3f}                                        | {v[2] / v[3]:.3f}")
out.append("   all four off, by the old maximum's age at step t:  names the smallest deficit | names the input with the largest remembered value (control) | number")
for a in range(9):
    if by_age[a, 2] > 100:
        out.append(f"      {a} steps old: {by_age[a, 0] / by_age[a, 2]:.3f} | {by_age[a, 1] / by_age[a, 2]:.3f} | {int(by_age[a, 2])}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_49_then{TAG}.txt").write_text(txt + "\n", encoding="utf-8")
