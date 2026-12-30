"""Juniper, 2026-12-30.  Addition to juniper_50 part b: a new runner-up that lies ABOVE neuron 4's level (but below the maximum).
Runner's page_numbers gives slopes 0.81 and 0.83 over the whole range S < x < M; mine below neuron 4's level were 1.0 (maximum
2-3 steps old), 0.5-0.7 (4), 0.03-0.45 (5 or more).  Guess: above neuron 4's level the input acts partly as a new maximum and
the maximum's remembered value rises by more than the input's rise over S, which would explain the difference.
Output: juniper_50b_above_top.txt
"""
import sys
import numpy as np
from juniper_levels import HERE

d = np.load(HERE / "juniper_30_units_data.npz")
X, V, TOP = d["X"], d["V"], d["TOP"]
n = len(X); idx = np.arange(n)
rows = []
for t in range(3, 9):
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    x = X[:, t + 1]
    g = (S > 0.2 * M) & (x > S) & (x < M)
    rows.append(np.column_stack([np.full(n, t + 1) - pM, x - S, V[idx, t + 1, pM] - V[idx, t, pM], x > TOP[:, t], (x - S) / (M - S)])[g])
r = np.concatenate(rows)
out = ["new runner-up x with S < x < M: rise of the maximum's remembered value one step after, against x - S (slope through zero)",
       "   maximum's age at that step | x below neuron 4's level: slope (pairs) | x above it: slope (pairs), share of the pairs | all: slope"]
for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 9), (1, 4), (5, 9)):
    g = (r[:, 0] >= lo) & (r[:, 0] <= hi)
    res = []
    for sel in (g & (r[:, 3] == 0), g & (r[:, 3] == 1), g):
        res.append(((r[sel, 1] @ r[sel, 2]) / max(r[sel, 1] @ r[sel, 1], 1e-12), int(sel.sum())))
    out.append(f"   {str(lo) if lo == hi else str(lo) + ' to ' + str(hi):>8s} steps old        | {res[0][0]:5.2f} ({res[0][1]})                        | {res[1][0]:5.2f} ({res[1][1]}), {res[1][1] / max(res[2][1], 1):.2f}            | {res[2][0]:5.2f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_50b_above_top.txt").write_text(txt + "\n", encoding="utf-8")
