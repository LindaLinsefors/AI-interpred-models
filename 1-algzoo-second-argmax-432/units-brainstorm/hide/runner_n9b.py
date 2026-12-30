"""Runner, 2026-12-30 (units brainstorm). How does neuron 9's pulse keep the new maximum from being named?

Same events as runner_n9.py.  With and without the pulse: the change (with - without) of the score of the new maximum and of
the old maximum, 1 and 2 steps after the pulse, split into: read directly / through each neuron of the state at that step,
and which neurons' on/off state differs.  Units of M_old.
Output: runner_n9b.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N = 300_000
X = sample(N, seed=1239)
step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)
acc = {}
h = np.zeros((N, 16)); M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1)
for te in range(0, 7):
    x = X[:, te]; h = step(h, x)
    ev = np.flatnonzero((x > M) & (S > 0)); e = te - pM[ev]; Mo, xo = M[ev], x[ev]
    S = np.where(x > M, M, np.maximum(S, x)); pM = np.where(x > M, te, pM); M = np.maximum(M, x)
    if len(ev) == 0:
        continue
    a = step(h[ev], X[ev, te + 1]); b = a.copy(); b[:, 9] = 0
    quiet = (X[ev, te + 1] < 0.5 * Mo)
    for j in (1, 2):
        xs = X[ev, te + 1 + j]; a, b = step(a, xs), step(b, xs); quiet &= xs < 0.5 * Mo
        for ee in (1, 2, 3, 4, 5):
            k = quiet & (e == ee)
            d = (a - b)[k] / Mo[k][:, None]
            anew, aold = 1 + j, ee + 1 + j
            c = acc.setdefault((ee, j), [0, np.zeros(16), np.zeros(16), np.zeros(16), np.zeros(16), 0.0, 0.0])
            c[0] += k.sum(); c[1] += (d * U[9 - anew]).sum(0); c[2] += (d * U[9 - aold]).sum(0)
            c[3] += (a[k] > 0).sum(0); c[4] += (b[k] > 0).sum(0)
            c[5] += (((a[k] @ (U[9 - anew] - U[9 - aold])) / Mo[k])).sum(); c[6] += (((b[k] @ (U[9 - anew] - U[9 - aold])) / Mo[k])).sum()
out = []
for (ee, j), (n, dn, do, on, off, ma, mb) in sorted(acc.items()):
    out.append(f"e = {ee}, {j} steps after the pulse (new maximum {1 + j} old, old maximum {ee + 1 + j} old), n = {n:,}")
    out.append(f"   score(new max) - score(old max): with {ma / n:+.1f}, without {mb / n:+.1f}   | change of the new max's score {dn.sum() / n:+.1f}, of the old max's {do.sum() / n:+.1f}")
    out.append("   through neuron      " + " ".join(f"{i:6d}" for i in range(16)))
    out.append("   new max's score     " + " ".join(f"{v:+6.1f}" for v in dn / n))
    out.append("   old max's score     " + " ".join(f"{v:+6.1f}" for v in do / n))
    out.append("   on with the pulse   " + " ".join(f"{v:6.2f}" for v in on / n))
    out.append("   on without          " + " ".join(f"{v:6.2f}" for v in off / n))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "runner_n9b.txt").write_text(txt + "\n", encoding="utf-8")
