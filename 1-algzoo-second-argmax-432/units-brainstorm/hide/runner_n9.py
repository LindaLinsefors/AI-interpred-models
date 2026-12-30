"""Runner, 2026-12-30 (units brainstorm). What is neuron 9's pulse for?

(1) Size of h[9] one step after a new maximum, against x - M_old, M_old, S_old (least squares), by age e of the old maximum.
(2) Remove that one pulse, let the sequence run on naturally, and see which answers change: correct answer lost to whom, by
    e and by the number of steps j since the pulse (answer read at that step; only while the new maximum stands).
Output: runner_n9.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N = 400_000
X = sample(N, seed=1238); R = np.arange(N)


def step(h, x):
    return np.maximum(x[:, None] * w + h @ W.T, 0)


out = []
reg = []; ch = {}
h = np.zeros((N, 16)); M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1)
for te in range(0, 8):
    x = X[:, te]; h = step(h, x)
    newM = (x > M) & (S > 0)                                               # old maximum and old runner-up positive
    ev = np.flatnonzero(newM); e = te - pM[ev]; Mo, So, xo = M[ev], S[ev], x[ev]; pMo, pSo = pM[ev], pS[ev]
    up = x > M; ns = ~up & (x > S)
    S = np.where(up, M, np.where(ns, x, S)); pS = np.where(up, pM, np.where(ns, te, pS))
    M = np.where(up, x, M); pM = np.where(up, te, pM)
    if len(ev) == 0:
        continue
    h1 = step(h[ev], X[ev, te + 1])
    reg.append(np.stack([h1[:, 9], xo - Mo, Mo, So, e, X[ev, te + 1]], 1))
    a, b = h1.copy(), h1.copy(); b[:, 9] = 0
    Sn, pSn, stand = np.where(X[ev, te + 1] > Mo, X[ev, te + 1], Mo), np.where(X[ev, te + 1] > Mo, te + 1, pMo), X[ev, te + 1] < xo
    for j in range(0, 9 - te):
        s = te + 1 + j
        if j > 0:
            xs = X[ev, s]; a, b = step(a, xs), step(b, xs)
            nr = xs > Sn; Sn = np.where(nr, xs, Sn); pSn = np.where(nr, s, pSn); stand &= xs < xo
        sa, sb = (a @ U.T)[:, 9 - s:], (b @ U.T)[:, 9 - s:]
        A, B = sa.argmax(1), sb.argmax(1)
        still = stand & (pSn == pMo)                                       # the old maximum is still the runner-up
        for ee in range(1, 8):
            k = still & (e == ee)
            if k.sum() < 200:
                continue
            c = ch.setdefault((ee, j), np.zeros(7))
            good = k & (A == pMo)
            c += [k.sum(), good.sum(), (good & (B == pMo)).sum(), (good & (B == te)).sum(), (good & (B == te - 1) & (ee != 1)).sum(),
                  (good & (B == pSo)).sum(), (good & (B > te)).sum()]
D = np.concatenate(reg)
out.append(f"(1) neuron 9 one step after a new maximum (old maximum and runner-up positive), {len(D):,} events; on in {np.mean(D[:, 0] > 0):.3f}")
out.append("    h[9] ~ a (x - M_old) + b M_old + c S_old + d x_next      R2    mean h9 / M_old")
for ee in range(1, 8):
    k = D[:, 4] == ee
    G = D[k][:, [1, 2, 3, 5]]; y = D[k, 0]; co = np.linalg.lstsq(G, y, rcond=None)[0]
    out.append(f"    e = {ee}:  {co[0]:+.2f}  {co[1]:+.2f}  {co[2]:+.2f}  {co[3]:+.2f}      {1 - np.var(y - G @ co) / np.var(y):.3f}    {np.mean(y) / np.mean(D[k, 2]):.2f}")
out += ["", "(2) that pulse removed.  States where the old maximum is still the runner-up and the network names it; share that then names",
        "    e  j |      n   right before | still right | new maximum | input before the new max | old runner-up | a later input"]
for (ee, j), c in sorted(ch.items()):
    if j in (0, 1, 2, 3, 5):
        g = c[1]
        out.append(f"    {ee}  {j} | {int(c[0]):7,}   {g / c[0]:.3f}       | {c[2] / g:.3f}       | {c[3] / g:.3f}       | {c[4] / g:.3f}                    | {c[5] / g:.3f}         | {c[6] / g:.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_n9.txt").write_text(txt + "\n", encoding="utf-8")
