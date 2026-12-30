"""Runner, 2026-12-30 (units brainstorm, round 2). Is there a simple rule for what a slice (a set of marks) leaves in the state?

H(set) for the 1023 zero-one histories.  Candidate rules, fitted by weighted least squares, one 16-vector per listed item:
  R1  [n >= 1]                                                              (1 vector)
  R2  R1 + [n = 1] * p_a  (the lone mark's own pattern, free per age)        (+10)
  R3  R2 + [n >= 2]                                                         (+1)
  R4  R3 + [n >= 2] * sum of one vector per marked age                       (+10)
  R5  R4 + [n = 2] * pattern per distance e of the two marks (settled marks)  (+9)
  R6  R4 + for n >= 2: what the SECOND mark met: pattern per (distance e of the first two marks), carried on by the ages since
Weights: how much each set weighs in natural inputs = mean width of its slice over N(0,1) sequences.
Printed: share of variance missed per mode (weighted, around the weighted mean); then functional test: replace every slice's
state by the rule's, sum over heights, ADD the true conflicts and negative inputs back, read the answer.
Output: runner_heights4.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, sample, w                                 # noqa: E402
from modes import LEFT, NAMES                                            # noqa: E402

o = np.array(ORD)


def final(X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


bits = (np.arange(1024)[:, None] >> np.arange(10)) & 1
H = final(bits.astype(float)); marks = bits[:, ::-1].astype(float); n = marks.sum(1)
N = 200_000
X = sample(N, seed=1304); R = np.arange(N)
od = np.argsort(-X, 1); V = np.maximum(np.take_along_axis(X, od, 1), 0)
g = V - np.concatenate([V[:, 1:], np.zeros((N, 1))], 1); masks = np.cumsum(1 << od, 1)
wt = np.zeros(1024)
np.add.at(wt, masks.ravel(), g.ravel()); wt /= wt.sum(); wt[0] = 0
h = final(X); pM, pS = od[:, 0], od[:, 1]; S = X[R, pS]
quiet = (S > 0) & (pM < 8) & (pS < 8)
rest = h - sum(g[:, [m]] * H[masks[:, m]] for m in range(10))             # conflicts + negative inputs

one, two = (n == 1).astype(float), (n >= 2).astype(float)
order = np.argsort(-bits, 1, kind="stable")                               # positions of marks, oldest first
first, second = order[:, 0], order[:, 1]; e12 = np.where(n >= 2, second - first, 0); a2 = 9 - second
F = {"R1": [np.ones(1024)]}
F["R2"] = F["R1"] + [one * marks[:, a] for a in range(10)]
F["R3"] = F["R2"] + [two]
F["R4"] = F["R3"] + [two * marks[:, a] for a in range(10)]
F["R5"] = F["R4"] + [(n == 2) * (e12 == e) * 1.0 for e in range(1, 10)]
F["R6"] = F["R4"] + [(n >= 2) * (e12 == e) * (a2 == a) * 1.0 for e in range(1, 10) for a in range(0, 10 - e)]
out = ["weight of sets by number of marks: " + "  ".join(f"{k}: {wt[n == k].sum():.3f}" for k in range(1, 8)), "",
       "share of the (weighted) variance missed      " + " ".join(f"{k:>7s}" for k in NAMES) + "      n4     n5     n9  | answers read from slices by the rule + true rest: right, same as network (quiet states)"]
sw = np.sqrt(wt)
ans = (h @ U.T).argmax(1)
for lab, f in F.items():
    G = np.stack(f, 1) * (n >= 1)[:, None]
    co, *_ = np.linalg.lstsq(G * sw[:, None], H * sw[:, None], rcond=None)
    P = G @ co; P[0] = 0
    r = []
    mu = lambda A: (wt[:, None] * A).sum(0) if A.ndim == 2 else (wt * A).sum()
    for k in NAMES:
        a, b = H[:, o] @ LEFT[k], P[:, o] @ LEFT[k]
        r.append((wt * np.abs(a - b) ** 2).sum() / (wt * np.abs(a - mu(a)) ** 2).sum())
    for u in (4, 5, 9):
        a, b = H[:, u], P[:, u]
        r.append((wt * (a - b) ** 2).sum() / (wt * (a - mu(a)) ** 2).sum())
    hh = sum(g[:, [m]] * P[masks[:, m]] for m in range(10)) + rest
    aa = (hh @ U.T).argmax(1)
    out.append(f"  {lab} ({np.linalg.matrix_rank(G):3d} vectors)                         " + " ".join(f"{x:7.3f}" for x in r)
               + f"  |  {np.mean((aa == pS)[quiet]):.3f}  {np.mean((aa == ans)[quiet]):.3f}")
out.append(f"  (network: {np.mean((ans == pS)[quiet]):.3f})")
txt = "\n".join(out)
print(txt)
(HERE / "runner_heights4.txt").write_text(txt + "\n", encoding="utf-8")
