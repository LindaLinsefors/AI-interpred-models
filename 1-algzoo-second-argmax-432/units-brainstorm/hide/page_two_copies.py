"""Runner, 2026-12-30. Why does switching the comparators off for one step have a lasting effect?   Claim: the old maximum's wave A_i = C_i - M (seen in the ceiling) is stored twice, in the comparators
and, equal, in the other neurons' deficits.  A larger input x erases the comparators' copy and leaves the other one.   Test, for old places p (2 or more steps old), over states:
   regress on A_p (before x), with the place's mean and x - M, lead taken into account by using deviations within a state (each state's mean over places removed):
     deficits before x:            slope on A expected 1 (the second copy is there)
     deficits after x:             slope still 1 (it stays)        ceiling after x: slope 0 (the first copy is gone)
     remembered values after x - before: slope -1
   read 1, 2, 3 zeros after x.   Control: a zero instead of x: slopes stay 1, 1, 0.
Guess: 1.0, 1.0, 0.0, -1.0 within 0.1 one step after x; the second copy fades by 5 to 10% per step.
Output: page_two_copies.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

n = 6; X = sample(200_000, seed=2401)[:, :n]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); h = np.zeros((N, 16))
for t in range(n):
    h = step(h, X[:, t])
od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; k = (X[R, s] > .2) & (np.maximum(m, s) <= n - 3) & (h[:, [4, 5, 9]].sum(1) < 1e-9); C = [1, 6, 7, 8]; O = [q for q in range(16) if q not in C]; P = n - 2; zero = np.zeros(N)


def parts(g, later):                                                     # g after n + later inputs (the last one a zero): ceiling, deficit at the old places 0 .. P-1
    D = (U[9 - n - later + 1:9 - n - later + 1 + P] - U[9]) / 61.8; return g[:, C] @ D[:, C].T, -(g[:, O] @ D[:, O].T)


dm = lambda a: (a - a.mean(1, keepdims=True))[k]; c0, d0 = parts(step(h, zero), 1); A = dm(c0); noM = np.ones((N, P), bool); noM[R, np.minimum(m, P - 1)] = False; q = noM[k]; own = np.maximum(X[:, :P], 0)
sl = lambda y, m_: (A * dm(y))[m_].sum() / (A[m_] ** 2).sum(); out = [f"{k.sum():,} calm states after {n} inputs; slope on the old wave A (deviations within a state over the {P} old places); all places | places other than the maximum's"]
allp = np.ones_like(q); x = 1.1 + .9 * np.random.default_rng(3).random(N); out.append(f"before:                       ceiling {sl(c0, allp):+.2f} | {sl(c0, q):+.2f}     deficit {sl(d0, allp):+.2f} | {sl(d0, q):+.2f}     remembered value {sl(c0 - d0, allp):+.2f} | {sl(c0 - d0, q):+.2f}")
for nm, y in (("larger input x", x), ("a zero instead", zero)):
    g = step(h, y)
    for j in (1, 2, 3):
        g = step(g, zero)
        if n + 1 + j <= 10:
            c, d = parts(g, 1 + j); r = (c - d) - (c0 - d0); out.append(f"{nm:16s} + {j} zeros:    ceiling {sl(c, allp):+.2f} | {sl(c, q):+.2f}     deficit {sl(d, allp):+.2f} | {sl(d, q):+.2f}     change of the remembered value {sl(r, allp):+.2f} | {sl(r, q):+.2f}")
txt = "\n".join(out); print(txt); (HERE / "page_two_copies.txt").write_text(txt + "\n", encoding="utf-8")
