"""Juniper, 2026-12-11: does the runner coordinate's content cause the errors of answers_between.py?  An intervention.

Linda's hypothesis: where zeta_runner holds S_prev instead of S_t, the network compares a new input with the wrong
value.  answers_between.py found extra errors for a new input just below S_t only after an overtaking at e = 5-6.
Here the runner coordinate itself is changed, along its own mode (right eigenvector), and nothing else:
  repair:   zeta += c_prev(e, kind) 0.9735^a_new (S_t - S_prev+)   (what it would hold had S_prev been fully replaced)
  degrade:  zeta -= (c_S(e, kind) - 1) 0.9735^a_new (S_t - S_prev+)  (leave S_t the coefficient 1.0 it has after an
            overtaking at e = 6, and give the rest to S_prev)
c_S, c_prev: table 2 of formula_main_case.md.  Then one more input x = S_prev+ + u (S_t - S_prev+) is fed and the
answer read.  Neurons pushed below 0 by the change are set to 0 (share of states printed).
Output: repair_runner.txt.   Run: python -B repair_runner.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent)); sys.path.insert(0, str(FS.parents[2] / "mechanistic-report" / "hide"))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from common import ORD, U, W, w                                    # noqa: E402
from modes import LEFT, RIGHT                                      # noqa: E402

ORD = np.array(ORD)
l, rv = np.real(LEFT["runner"]) / w[4], np.real(RIGHT["runner"]) * w[4]      # zeta/w_4 = h[ORD] @ l;  l @ rv = 1
CS = {True: [6.35, 6.98, 7.10, 6.13, 4.04, 1.98, 1.45], False: [6.49, 6.57, 6.53, 5.38, 3.05, 1.00, 0.60]}    # new runner-up / overtaking
CP = {True: [0.51, 0.47, 0.58, 1.09, 2.83, 4.13, 4.40], False: [0.37, 0.46, 0.47, 1.40, 3.25, 4.96, 5.53]}

rng = np.random.default_rng(1213)
X, t = natural(rng, 6_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8)
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X)
h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
sv = np.maximum(q["Sv"], 0); width = q["S"] - sv
a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
cs = np.where(nru, np.array(CS[True])[e - 1], np.array(CS[False])[e - 1])
cp = np.where(nru, np.array(CP[True])[e - 1], np.array(CP[False])[e - 1])
dec = 0.97349 ** a_new
u = rng.random(n); x = sv + u * width


def answer(delta):
    h2 = h.copy()
    h2[:, ORD] += delta[:, None] * rv
    clipped = (h2 < 0).any(1)
    h2 = np.maximum(h2, 0)
    h3 = np.maximum(x[:, None] * w + h2 @ W.T, 0)
    return 9 - np.argmax(h3 @ U.T, 1), clipped, h2[:, ORD] @ l - h[:, ORD] @ l


arms = {"as is": np.zeros(n), "repair": cp * dec * width, "half repair": 0.5 * cp * dec * width, "degrade": -(cs - 1) * dec * width}
res = {k: answer(d) for k, d in arms.items()}
out = [f"main-case states at t <= 8, S_t > 0: {n:,}.  One more input x = S_prev+ + u (S_t - S_prev+).  (l @ rv = {l @ rv:.6f})",
       "cells: share of answers naming S_t (right) / naming the new input, by position u of the new input", ""]
edges = [0, 0.5, 0.75, 0.9, 1.0]
groups = [("e = 2-3", (e >= 2) & (e <= 3)), ("e = 4", e == 4), ("e = 5-6", (e >= 5) & (e <= 6))]
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    for lab, eg in groups:
        k0 = sel & eg
        out.append(f"-- {kind}, {lab} ({k0.sum():,} states): arm | " + " | ".join(f"u {a:.2f}-{b:.2f}" for a, b in zip(edges, edges[1:]))
                   + " | share of states with a neuron set to 0 | mean change of zeta/w_4 achieved / intended")
        for arm, (ans, clipped, dz) in res.items():
            cells = []
            for a, b in zip(edges, edges[1:]):
                k = k0 & (u >= a) & (u < b)
                cells.append(f"{(ans[k] == q['aS'][k] + 1).mean():.3f} / {(ans[k] == 0).mean():.3f}")
            out.append(f"{arm:>11} | " + " | ".join(cells) + f" | {clipped[k0].mean():.3f} | {dz[k0].mean():+.2f} / {arms[arm][k0].mean():+.2f}")
        out.append("")
(HERE / "repair_runner.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
