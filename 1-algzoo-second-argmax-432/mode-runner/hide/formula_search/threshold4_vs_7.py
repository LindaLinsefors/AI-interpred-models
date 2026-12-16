"""W20 (Runner, 2026-12-12; Juniper's remark): do neuron 4's threshold and comparator 7's threshold track each other?

At the event step, theta_n = W[n,:] h_(te-1) / |w_n| for comparator n (input weight negative), and neuron 4 fires when
x > theta_4 with theta_4 = -W[4,:] h_(te-1) / w_4 (input weight positive).  Both are regressed per e on
(M_old, S_prev+), as in table 3, giving rho_4(e) and rho_7(e) (fraction of the way from S_prev+ to M_old), and the
median of (theta_7 - theta_4) / M_old.  Prediction (Juniper): rho_4 and rho_7 agree within about 0.06 at every e.
Output: threshold4_vs_7.txt.   Run: python -B threshold4_vs_7.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import W, w                          # noqa: E402

X, t = natural(np.random.default_rng(1211), 2_500_000)
q = F.quantities(X, t)
m = F.mask(q, "main")
X, q = X[m], {k: v[m] for k, v in q.items()}
a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
h = np.zeros((len(X), 16)); hb = np.zeros((len(X), 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    hb = np.where((c == 8 - a_new)[:, None], h, hb)
th7 = hb @ W[7] / abs(w[7])
th4 = -(hb @ W[4]) / w[4]
A = np.column_stack([Mold, Sp])
out = [f"main case, S_t > 0, {len(X):,} states, both kinds pooled", "e | rho_4 (a, b) | rho_7 (a, b) | median (theta_7 - theta_4) / M_old | share with |diff| < 0.05 M_old"]
for ee in range(1, 8):
    k = e == ee
    c4 = np.linalg.lstsq(A[k], th4[k], rcond=None)[0]
    c7 = np.linalg.lstsq(A[k], th7[k], rcond=None)[0]
    dd = (th7[k] - th4[k]) / Mold[k]
    out.append(f"{ee} | {c4[0]:5.2f} {c4[1]:5.2f} | {c7[0]:5.2f} {c7[1]:5.2f} | {np.median(dd):+.3f} | {(np.abs(dd) < 0.05).mean():.2f}")
txt = "\n".join(out)
print(txt)
(HERE / "threshold4_vs_7.txt").write_text(txt + "\n", encoding="utf-8")
