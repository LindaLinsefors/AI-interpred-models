"""Runner, 2026-12-30 (units brainstorm). The ledger again, with clipped wave neurons as closed doors instead of as sources.

runner_slots7.py booked every clipped neuron as an extra source on top of the resting map.  Neuron 0 is off in 99% of states
whose maximum is 2 steps old, and neuron 5's mark enters the tape largely THROUGH neuron 0 (W[0,5] = -0.91, U[7,0] = -2.90).
So here a clipped wave neuron simply blocks whatever part of a pattern would pass through it at that step (exact as well:
h = on * pre).  Only the comparators' switching is a source.  Sources: neuron 5's pulses, neuron 4's, neuron 9's, comparators
(with the inputs' direct patterns).
Printed: score(runner-up) - score(X) by source, quiet final states, units of M; and the effective mark per unit of pulse of
neuron 5 on its own input's entry: for inputs that were a new maximum and for inputs that only came second.
Output: runner_slots12.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, U, W, o, w                                  # noqa: E402
from common import sample                                                # noqa: E402

N = 300_000
X = sample(N, seed=1233); R = np.arange(N)
Us = U[::-1]
h = np.zeros((N, 16)); C = np.isin(o, [1, 6, 7, 8])
f32 = np.float32
P5 = np.zeros((10, N, 13), f32); P4 = np.zeros((10, N, 13), f32); P9 = np.zeros((10, N, 13), f32); PC = np.zeros((10, N, 13), f32)
M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1); ever = np.zeros((N, 10), bool)
am5 = np.zeros((N, 10)); hist = []
AT = A.T.astype(f32)
eff = {}
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    clip = np.maximum(-pre, 0)[:, o]
    gate = np.where(C, True, pre[:, o] > 0)
    for c in range(t):
        for Q in (P5, P4, P9, PC):
            Q[c] = Q[c] @ AT
    if t >= 1:
        P4[t - 1] += (h[:, [4]] * W[o, 4]).astype(f32)
        P5[max(t - 2, 0)] += (h[:, [5]] * W[o, 5]).astype(f32)
        P9[max(t - 2, 0)] += (h[:, [9]] * W[o, 9]).astype(f32)
    PC[t] += (clip * C + X[:, t, None] * w[o]).astype(f32)
    for c in range(t + 1):
        for Q in (P5, P4, P9, PC):
            Q[c] *= gate
    h = np.maximum(pre, 0)
    if t >= 1:
        am5[:, t - 1] = h[:, 5]
    x = X[:, t]; newM = x > M; newS = ~newM & (x > S)
    S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, t, pS))
    M = np.where(newM, x, M); pM = np.where(newM, t, pM); ever[:, t] = newM
tot = h @ Us.T
direct = h[:, [4, 5, 9]] @ Us[:, [4, 5, 9]].T
chk = (P5.sum(0) + P4.sum(0) + P9.sum(0) + PC.sum(0)) @ Us[:, o].T + direct
assert np.allclose(chk, tot, atol=2e-2), np.abs(chk - tot).max()
quiet = (S > 0) & (9 - pM >= 2) & (9 - pS >= 2)
was = quiet & ever[R, pS]; came = quiet & ~ever[R, pS]
pT = np.argsort(X, 1)[:, -3]
UoN = Us[:, o]
cols = ["n5: S's own", "n5: X's own", "n5: others", "n4: S's own", "n4: X's own", "n4: others", "n9", "comparators", "all"]
out = [f"{N:,} sequences, seed 1233; quiet final states {quiet.sum():,}: came second {came.sum():,}, was overtaken {was.sum():,}",
       "score(runner-up) - score(X), units of M: mean (sd)", "", f"{'':46s}" + "".join(f"{c:>15s}" for c in cols)]


def line(lab, k, p):
    i = np.flatnonzero(k); D = UoN[9 - pS[i]] - UoN[9 - p[i]]; m = M[i]
    g = lambda V: (V * D).sum(1) / m
    v = {"n5: S's own": g(P5[pS[i], i]), "n5: X's own": g(P5[p[i], i]), "n4: S's own": g(P4[pS[i], i]), "n4: X's own": g(P4[p[i], i])}
    v["n5: others"] = g(P5[:, i].sum(0)) - v["n5: S's own"] - v["n5: X's own"]
    v["n4: others"] = g(P4[:, i].sum(0)) - v["n4: S's own"] - v["n4: X's own"]
    v["n9"] = g(P9[:, i].sum(0)); v["comparators"] = g(PC[:, i].sum(0))
    v["all"] = (tot[i, 9 - pS[i]] - tot[i, 9 - p[i]]) / m
    out.append(f"{lab:46s}" + "".join(f"{v[c].mean():+8.1f} ({v[c].std():4.1f})" for c in cols))


line("X = maximum; came second", came, pM); line("X = maximum; was overtaken", was, pM)
line("X = third; came second", came, pT); line("X = third; was overtaken", was, pT)
rng = np.random.default_rng(1); q = rng.integers(0, 8, N)
small = quiet & (q != pM) & (q != pS) & (X[R, q] < 0.3 * S)
line("X = random small input; came second", small & came, q); line("X = random small input; was overtaken", small & was, q)
line("X = newest input", quiet, np.full(N, 9))
out += ["", "effective mark of neuron 5's pulse on its own input's entry at the last step, per unit of h[5] (h[5] > 1): median (quartiles)",
        "  age    was a new maximum when it arrived      came second when it arrived"]
for a in range(2, 10):
    p = 9 - a; k0 = (am5[:, p] > 1)
    s = (P5[p] * UoN[a]).sum(1) / np.maximum(am5[:, p], 1e-9)
    r = []
    for kk in (k0 & ever[:, p], k0 & ~ever[:, p]):
        r.append(f"{np.median(s[kk]):+5.2f} ({np.quantile(s[kk], .25):+5.2f} {np.quantile(s[kk], .75):+5.2f})  n {kk.sum():7,}" if kk.sum() > 100 else "      -")
    out.append(f"   {a}     {r[0]:38s} {r[1]}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots12.txt").write_text(txt + "\n", encoding="utf-8")
