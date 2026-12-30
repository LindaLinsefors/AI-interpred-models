"""Runner, 2026-12-30 (units brainstorm, round 2). Is neuron 2 the 'something nearby that is better' than the level mode?

Linda, 12-30: the level mode is 'almost the max, but then there's some discrepancies, so it might be something nearby'.
Weights: level and runner modes are each about half neuron 2 and half belt (runner_blocks3).  So compare, against M(t-1)^+:
   the level coordinate, neuron 2, and the thing neuron 4 and the comparators read from neuron 2.
Natural states t = 2..9; also by the age of M(t-1), on lone marks, and where the maximum is contested.
Also the belt's own total (left eigenvector of the belt's block at 1.025) against the runner coordinate: what do they hold?
Output: runner_level.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, sample, w                                 # noqa: E402
from modes import LEFT                                                   # noqa: E402

o = list(ORD); B = [0, 3, 10, 11, 12, 13, 14, 15]
lam, V = np.linalg.eig(W[np.ix_(B, B)]); k = np.argmax(lam.real); lb = np.linalg.inv(V)[k].real; lb /= lb @ W[B, 5]   # 1 per unit of neuron 5
N = 200_000
X = sample(N, seed=1311); R = np.arange(N)
rows = []
h = np.zeros((N, 16)); M = np.full(N, 0.0); pM = np.full(N, -1); S = np.zeros(N)
for t in range(10):
    x = X[:, t]; M0, pM0, S0 = M.copy(), pM.copy(), S.copy()
    h = np.maximum(x[:, None] * w + h @ W.T, 0)
    if t >= 2:
        q = M0 > 0
        rows.append(np.stack([M0[q], S0[q], (t - pM0)[q], h[q, 2], h[q][:, o] @ LEFT["level"].real, h[q][:, o] @ LEFT["runner"].real, h[q][:, B] @ lb, x[q]], 1))
    new = x > M; ns = ~new & (x > S)
    S = np.where(new, M, np.where(ns, x, S)); pM = np.where(new, t, pM); M = np.where(new, x, M)
D = np.concatenate(rows); M0, S0, a, h2, lev, run, tot, x = D.T
out = [f"{len(D):,} natural states, t = 2..9, M(t-1) > 0, seed 1311", "", "read-out        = c M(t-1)      R2      sd of read-out / (c M)     mean of read-out / (c M) by age of M(t-1): 1 .. 9"]
for lab, y in (("level mode", lev), ("neuron 2", h2)):
    c = (y @ M0) / (M0 @ M0); r = y / (c * M0); big = M0 > 0.3
    out.append(f"   {lab:12s} {c:7.2f}       {1 - ((y - c * M0) ** 2).sum() / ((y - y.mean()) ** 2).sum():.4f}       {r[big].std():.3f}                   " + " ".join(f"{r[big & (a == j)].mean():.3f}" for j in range(1, 10)))
G = np.stack([M0, np.minimum(np.maximum(x, S0), M0), S0, np.maximum(x - M0, 0)], 1)
out += ["", "least squares: read-out on M(t-1), S_t (runner-up now, old maximum at a new one), S(t-1), x - M (new maximum's excess)"]
for lab, y in (("level mode", lev), ("neuron 2", h2), ("runner mode", run), ("belt's total", tot)):
    co = np.linalg.lstsq(G, y, rcond=None)[0]
    out.append(f"   {lab:12s} " + "  ".join(f"{c:+7.2f}" for c in co) + f"     R2 {1 - ((y - G @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum():.4f}")
bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)
H = np.zeros((1024, 16))
for t in range(10):
    H = np.maximum(bits[:, t, None] * w + H @ W.T, 0)
mk = bits[:, ::-1]; n = mk.sum(1); new = np.where(n > 0, mk.argmax(1), 99)
out += ["", "zero-one histories, settled sets: mean (sd) by number of marks 1..6"]
for lab, y in (("level mode / 10.16", H[:, o] @ LEFT["level"].real / w[4]), ("neuron 2 / 17.3", H[:, 2] / 17.3), ("runner mode / 10.16", H[:, o] @ LEFT["runner"].real / w[4]), ("belt's total", H[:, B] @ lb)):
    out.append(f"   {lab:20s} " + "  ".join(f"{y[(n == j) & (new >= 2)].mean():6.2f} ({y[(n == j) & (new >= 2)].std():.2f})" for j in range(1, 7)))
out.append("   two marks, by their distance e = 1..7 (newest mark 2 old): belt's total " + " ".join(f"{(H[(1 << 7) + (1 << (7 - e))][B] @ lb):6.2f}" for e in range(1, 8))
           + " | runner mode " + " ".join(f"{(H[(1 << 7) + (1 << (7 - e))][o] @ LEFT['runner'].real / w[4]):5.2f}" for e in range(1, 8)))
out.append("   one mark, by its age 2..9: belt's total " + " ".join(f"{(H[1 << (9 - e)][B] @ lb):6.2f}" for e in range(2, 10)) + " | neuron 2 / 17.3 " + " ".join(f"{H[1 << (9 - e)][2] / 17.3:5.3f}" for e in range(2, 10)))
txt = "\n".join(out)
print(txt)
(HERE / "runner_level.txt").write_text(txt + "\n", encoding="utf-8")
