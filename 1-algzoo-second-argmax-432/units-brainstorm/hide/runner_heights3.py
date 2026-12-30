"""Runner, 2026-12-30 (units brainstorm, round 2). What the sum over heights misses, exactly: conflicts between slices.

Slice m = heights between v_(m+1) and v_m, width g_m, history = ones at the top-m positions.  Run all slices beside the real
sequence.  With D = on/off in the real run, D_m = on/off in slice m, pre_m = slice m's pre-activation:
    r = h - sum_m g_m h_m   obeys   r(t) = D(t) W r(t-1) + d(t),    d_n(t) = sum_m g_m (D_n - D_(m,n)) pre_(m,n) + D_n w_n min(x_t, 0)
The first part of d is <= 0 and is nonzero only where the real run and a slice disagree about neuron n: a conflict.
(The last term is the negative inputs, kept apart.)
Printed: score(maximum) - score(runner-up), quiet final states, units of M: from the slices, from conflicts by neuron, from
negative inputs; then the conflicts of the main neurons by the step at which they happen, relative to the later of the two.
Output: runner_heights3.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N = 60_000
X = sample(N, seed=1303); R = np.arange(N)
od = np.argsort(-X, 1); V = np.maximum(np.take_along_axis(X, od, 1), 0)
g = V - np.concatenate([V[:, 1:], np.zeros((N, 1))], 1)                   # (N, 10)
rank = np.argsort(od, 1)                                                 # rank[p] = 0 for the maximum
pM, pS, pT = od[:, 0], od[:, 1], od[:, 2]; M, S = X[R, pM], X[R, pS]
quiet = (S > 0) & (pM < 8) & (pS < 8)
later = np.maximum(pM, pS)
h = np.zeros((N, 16)); hm = np.zeros((10, N, 16))
f32 = np.float32
Rn = np.zeros((16, 10, N, 16), f32)                                      # r by source neuron and step of the conflict
Rx = np.zeros((N, 16), f32)                                              # r from negative inputs
WT = W.T.astype(f32)
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    D = pre > 0
    for s in range(t):
        for n in range(16):
            Rn[n, s] = (Rn[n, s] @ WT) * D
    Rx = (Rx @ WT) * D + (np.minimum(X[:, [t]], 0) * w * D).astype(f32)
    for m in range(10):
        pm = (rank[:, t] <= m)[:, None] * w + hm[m] @ W.T
        d = (g[:, [m]] * (D.astype(float) - (pm > 0)) * pm).astype(f32)
        for n in range(16):
            Rn[n, t, :, n] += d[:, n]
        hm[m] = np.maximum(pm, 0)
    h = np.maximum(pre, 0)
tot = sum(g[:, [m]] * hm[m] for m in range(10))
chk = tot + Rn.sum((0, 1)) + Rx
assert np.allclose(chk, h, atol=2e-2), np.abs(chk - h).max()


def margin(A, p, q):
    """score(p) - score(q) of states A (N, 16), units of M"""
    return ((A * (U[p] - U[q])).sum(1) / M)


out = [f"{N:,} sequences, seed 1303, quiet final states {quiet.sum():,}", ""]
came, was = quiet & (pS > pM), quiet & (pS < pM)
for lab, p in (("maximum - runner-up", pM), ("third - runner-up", pT)):
    out.append(f"{lab}: mean (sd), units of M          came second        | was overtaken")
    f = lambda A: "   ".join(f"{margin(A, p, pS)[k].mean():+6.1f} ({margin(A, p, pS)[k].std():4.1f})" for k in (came, was))
    out.append(f"   network                              {f(h)}")
    out.append(f"   sum over slices                      {f(tot)}")
    out.append(f"   negative inputs                      {f(Rx)}")
    out.append(f"   all conflicts                        {f(Rn.sum((0, 1)))}")
    for n in range(16):
        A = Rn[n].sum(0)
        if max(abs(margin(A, p, pS)[came].mean()), abs(margin(A, p, pS)[was].mean())) > 0.6:
            out.append(f"      conflicts at neuron {n:2d}            {f(A)}")
    out.append("")
out.append("conflicts (maximum - runner-up) by step after the later of the two arrived, -1 = before; units of M, mean")
mg = np.stack([[margin(Rn[n, s], pM, pS) for s in range(10)] for n in range(16)])   # (16, 10, N)
for lab, k in (("came second", came), ("was overtaken", was)):
    out.append(f"  {lab}:  neuron |  before    0      1      2      3     4+")
    for n in range(16):
        r = []
        for j in (-1, 0, 1, 2, 3, 4):
            v = np.zeros(N)
            for s in range(10):
                rel = s - later
                sel = (rel < 0) if j == -1 else (rel >= 4) if j == 4 else (rel == j)
                v += np.where(sel, mg[n, s], 0)
            r.append(v[k].mean())
        if np.abs(r).max() > 0.5:
            out.append(f"                 {n:2d}    | " + " ".join(f"{x:+6.1f}" for x in r))
txt = "\n".join(out)
print(txt)
(HERE / "runner_heights3.txt").write_text(txt + "\n", encoding="utf-8")
