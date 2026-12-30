"""Runner, 2026-12-30 (units brainstorm, round 2). Votes by neuron group in natural final states.

Score of input a = belt's part (0, 3, 10-15) + comparators' part (1, 6, 7, 8) + neuron 2's part + pulses' part.
For the maximum, the runner-up, the third and a small old input (0 < x < S/2 or negative, age >= 2): each part minus its mean
over the ages 2..9, in units of M, mean (sd); quiet final states; and as a law:
   comparators' part of the maximum = - K (M - S)?     belt's part of the maximum = + K (M - S) + (what the runner-up has)?
Then the same state read three ways: argmax of the belt alone, of the comparators alone, of both.
Output: runner_votes.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

G = {"belt": [0, 3, 10, 11, 12, 13, 14, 15], "comparators": [1, 6, 7, 8], "neuron 2": [2], "pulses": [4, 5, 9]}
N = 300_000
X = sample(N, seed=1310); R = np.arange(N)
h = np.zeros((N, 16))
for t in range(10):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
od = np.argsort(-X, 1); pM, pS, pT = od[:, 0], od[:, 1], od[:, 2]; M, S, T = X[R, pM], X[R, pS], X[R, pT]
q = (S > 0) & (pM < 8) & (pS < 8)
P = {k: h[:, i] @ U[:, i].T for k, i in G.items()}                        # (N, 10) by position
P["all"] = h @ U.T
old = np.arange(10) < 8
Pc = {k: v - v[:, old].mean(1, keepdims=True) for k, v in P.items()}
rng = np.random.default_rng(1); ps = rng.integers(0, 8, N); small = q & (X[R, ps] < 0.5 * S) & (ps != pM) & (ps != pS)
out = [f"{q.sum():,} quiet final states, seed 1310; votes minus the mean over the inputs of age >= 2, units of M: mean (sd)", "",
       "                          " + "".join(f"{k:>18s}" for k in Pc)]
for lab, p, k in (("maximum", pM, q), ("runner-up", pS, q), ("third (age >= 2)", pT, q & (pT < 8)), ("a small old input", ps, small), ("newest input", np.full(N, 9), q)):
    out.append(f"   {lab:22s} " + "".join(f"{(v[R, p][k] / M[k]).mean():+10.1f} ({(v[R, p][k] / M[k]).std():4.1f})" for v in Pc.values()))
out += ["", "by the lead (M - S)/M: maximum's votes from the belt | from the comparators | sum;   runner-up's from the belt | comparators | sum"]
lead = (M - S) / M
for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .8), (.8, 1)):
    k = q & (lead >= lo) & (lead < hi); m = M[k]
    f = lambda p, n: (Pc[n][R, p][k] / m).mean()
    out.append(f"   {lo:.1f}-{hi:.1f}: {f(pM, 'belt'):+6.1f} | {f(pM, 'comparators'):+6.1f} | {f(pM, 'all'):+6.1f}      {f(pS, 'belt'):+6.1f} | {f(pS, 'comparators'):+6.1f} | {f(pS, 'all'):+6.1f}")
g = np.stack([M - S, S], 1)[q]
out += ["", "least squares on (M - S) and S:"]
for lab, p in (("maximum", pM), ("runner-up", pS)):
    for n in ("belt", "comparators", "all"):
        y = Pc[n][R, p][q]; co = np.linalg.lstsq(g, y, rcond=None)[0]
        out.append(f"   {lab:10s} {n:12s}: {co[0]:+6.1f} (M - S) {co[1]:+6.1f} S     R2 {1 - ((y - g @ co) ** 2).sum() / (y ** 2).sum():.2f} (through 0)")
out += ["", "largest entry among ages >= 2 when only one part is read: share that is the maximum | runner-up | third"]
for n in ("belt", "comparators", "all"):
    a = Pc[n][:, :8].argmax(1)[q]
    out.append(f"   {n:12s} {np.mean(a == pM[q]):.3f} | {np.mean(a == pS[q]):.3f} | {np.mean(a == pT[q]):.3f}")
b = Pc["belt"][:, :8].copy(); b[R, np.minimum(pM, 7)] = -1e9
out.append(f"   belt, with the maximum struck out: runner-up {np.mean(b.argmax(1)[q] == pS[q]):.3f}, third {np.mean(b.argmax(1)[q] == pT[q]):.3f}")
out.append(f"   comparators: smallest entry is the maximum's in {np.mean(Pc['comparators'][:, :8].argmin(1)[q] == pM[q]):.3f} (within one place: {np.mean(np.abs(Pc['comparators'][:, :8].argmin(1)[q] - pM[q]) <= 1):.3f})")
txt = "\n".join(out)
print(txt)
(HERE / "runner_votes.txt").write_text(txt + "\n", encoding="utf-8")
