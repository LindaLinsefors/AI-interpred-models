"""Juniper, 2026-12-16, for table 8 of ../report.md (Linda asked for a row per pulse neuron): the pulse neurons' piece of
the margin 'old maximum - old runner-up' at an overtaking, event run minus baseline run, split into neurons 4, 5, 9.
Same seed, draws and selection as handover.py (block A); the three rows must add up to its 'pulses' row
(0.06, 0.21, 0.01), which is checked below.

Output: handover_pulses.txt.   Run: python -B handover_pulses.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                   # noqa: E402


def run(X, upto):
    h = np.zeros((len(X), 16)); H = []
    for c in range(upto + 1):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H.append(h)
    return np.stack(H, 1)


rng = np.random.default_rng(1212)
tot = np.zeros((3, 3)); n_all = 0                             # (pulse neuron, step te + j)
for te in range(3, 8):
    X = rng.standard_normal((400_000, 10))
    pre = X[:, :te]
    o = np.argsort(pre, 1)
    pM, pS = o[:, -1], o[:, -2]
    r = np.arange(len(X))
    Mp, Sp, x = pre[r, pM], pre[r, pS], X[:, te]
    quiet = (Sp > 0) & (pM <= te - 2) & (pS <= te - 2)
    Xe = X.copy(); Xe[:, te + 1:] = 0
    Xb = Xe.copy(); Xb[:, te] = 0
    He, Hb = run(Xe, te + 2), run(Xb, te + 2)
    m = quiet & (x > Mp)
    n_all += int(m.sum())
    for j in range(3):
        tau = te + j
        iM, iS = 9 - (tau - pM[m]), 9 - (tau - pS[m])
        for a, p in enumerate((4, 5, 9)):
            d = (He[m, tau, p] - Hb[m, tau, p]) * (U[iM, p] - U[iS, p]) / Mp[m]
            tot[a, j] += d.sum()
tot /= n_all
out = [f"Overtaking events of handover.py (block A): {n_all:,} events.  Margin 'old max - old runner-up', event minus baseline,",
       "the piece of each pulse neuron, in score units per unit of the old maximum (mean).",
       "              te     te + 1     te + 2"]
for a, p in enumerate((4, 5, 9)):
    out.append(f"   neuron {p}  " + "".join(f"{v:9.2f}  " for v in tot[a]))
out.append("   sum       " + "".join(f"{v:9.2f}  " for v in tot.sum(0)) + "  (handover.txt, row 'pulses': 0.06, 0.21, 0.01)")
assert n_all == 116_562 and np.allclose(tot.sum(0), [0.06, 0.21, 0.01], atol=0.006)
(HERE / "handover_pulses.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
