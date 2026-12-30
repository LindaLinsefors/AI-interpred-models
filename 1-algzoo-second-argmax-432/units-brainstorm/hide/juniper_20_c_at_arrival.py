"""Juniper, 2026-12-30. The constant c of 'score = value + c x largest of the others' at the step a new maximum arrives.
In that formula, raising a new maximum x by 1 raises its own score by 61.8 and every other score by 61.8 c, so the new
maximum's score against an old input changes by 61.8 (1 - c).  Measured: finite difference of the scores between
x_t = 1.5 M and x_t = 1.6 M (M = maximum so far), newest place against every old place, real states after 3..8 inputs.
My estimate from the weights before running: about -56 per unit, c = 1.9.
Output: juniper_20_c_at_arrival.txt
"""
import sys
import numpy as np
from juniper_levels import HERE, U, sample, step

n = 40_000
X = sample(n, seed=1249)
h = np.zeros((n, 16)); rows = []
for t in range(9):
    if t >= 3:
        M = X[:, :t].max(1)
        ok = M > 0.3
        s1 = step(h[ok], 1.5 * M[ok]) @ U.T
        s2 = step(h[ok], 1.6 * M[ok]) @ U.T
        d = (s2 - s1) / (0.1 * M[ok])[:, None]
        for a in range(1, t + 1):
            rows.append(np.c_[np.full(ok.sum(), a), d[:, 9] - d[:, 9 - a]])
    h = step(h, X[:, t])
R = np.concatenate(rows)
out = ["slope of (score of the new maximum - score of the old input of age a) per unit of the new maximum's value",
       "  age a   mean     sd     implied c = 1 - slope / 61.8"]
for a in range(1, 9):
    v = R[R[:, 0] == a, 1]
    out.append(f"   {a}    {v.mean():7.1f} {v.std():6.1f}    {1 - v.mean() / 61.8:.2f}")
v = R[:, 1]
out.append(f"  all    {v.mean():7.1f} {v.std():6.1f}    {1 - v.mean() / 61.8:.2f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_20_c_at_arrival.txt").write_text(txt + "\n", encoding="utf-8")
