"""Runner, 2026-12-30 (units brainstorm). What does the score of each entry depend on?  Exact local derivatives.

The network is piecewise linear and of degree 1, so in each state  score(a) = sum_b J[a, b] x_b  exactly, J = local Jacobian.
Law to test (one rule for every cell, no cases):
     score(a) = K * min(x_a, largest of the OTHER inputs) + (same for all a), minus a small bias on the maximum
i.e. the runner-up's entry follows its own value S; the maximum's entry follows S too (it is capped), not its own value M;
the third's entry follows T if it was ever marked.
Prints, for quiet final states, the mean (sd) derivative of score(entry A) - score(entry B) with respect to M, S, T (third
largest), the newest input and the sum over all others.
Output: runner_slots9.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N = 60_000
X = sample(N, seed=1235); R = np.arange(N)
h = np.zeros((N, 16)); J = np.zeros((N, 16, 10))
M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1); ever = np.zeros((N, 10), bool)
fired5 = np.zeros((N, 10), bool)
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    J = np.einsum("nm,bmc->bnc", W, J); J[:, :, t] += w
    on = pre > 0
    J *= on[:, :, None]; h = pre * on
    if t >= 1:
        fired5[:, t - 1] = on[:, 5]
    x = X[:, t]; newM = x > M; newS = ~newM & (x > S)
    S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, t, pS))
    M = np.where(newM, x, M); pM = np.where(newM, t, pM); ever[:, t] = newM
s = h @ U.T; Js = np.einsum("en,bnc->bec", U, J)                        # score by position e = 0..9
assert np.allclose(np.einsum("bec,bc->be", Js, X), s, atol=1e-6)
pT = np.argsort(X, 1)[:, -3]
quiet = (S > 0) & (9 - pM >= 2) & (9 - pS >= 2) & (pT != 9)
was = quiet & ever[R, pS]; came = quiet & ~ever[R, pS]
tm = fired5[R, pT]
out = [f"{N:,} sequences, seed 1235; quiet final states (third largest not the newest): {quiet.sum():,}",
       "derivative of score(A) - score(B): mean (sd over states)", ""]
cols = ["wrt M", "wrt S", "wrt T", "wrt newest", "wrt all others", "sum"]
out.append(f"{'':62s}" + "".join(f"{c:>17s}" for c in cols))


def line(lab, k, a, b):
    i = np.flatnonzero(k); D = Js[i, a[i]] - Js[i, b[i]]; r = np.arange(len(i))
    g = [D[r, pM[i]], D[r, pS[i]], D[r, pT[i]], D[:, 9]]
    allv = D.sum(1)
    g += [allv - sum(g), allv]
    out.append(f"{lab:62s}" + "".join(f"{v.mean():+9.1f} ({v.std():5.1f})" for v in g))


line("runner-up - maximum; runner-up came second", came, pS, pM)
line("runner-up - maximum; runner-up was overtaken", was, pS, pM)
line("runner-up - third; third was marked, came second", came & tm, pS, pT)
line("runner-up - third; third was marked, was overtaken", was & tm, pS, pT)
line("runner-up - third; third never marked", quiet & ~tm, pS, pT)
line("runner-up - newest input", quiet, pS, np.full(N, 9))
rng = np.random.default_rng(1); q = rng.integers(0, 8, N)
small = quiet & (q != pM) & (q != pS) & (q != pT) & ~fired5[R, q]
line("runner-up - an input that was never marked", small, pS, q)
line("maximum - an input that was never marked", small, pM, q)
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots9.txt").write_text(txt + "\n", encoding="utf-8")
