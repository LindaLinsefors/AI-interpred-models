"""Juniper, 2026-12-11: is the pulse write two steps after an event neuron 5 reading the comparators that stayed ON?

Main case, S_t > 0, event step t_e.  Neuron 5 at t_e + 1 has input  W[5, :] h_(te) + w_5 x_(te+1); its activity
writes (l . W[N, 5]) h_5 into zeta_runner at t_e + 2.  Split neuron 5's input by source (comparators 1, 6, 7, 8 at
t_e; wave neurons at t_e; pulse neurons 4, 5, 9 at t_e; the next input), multiply by the write factor, and regress
each part on (M_t, S_t, S_prev+), over the states where neuron 5 is on at t_e + 1.  Also: share of states where it
is on, and the write of neuron 9.
Output: neuron5_channel.txt.   Run: python -B neuron5_channel.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent))
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402

ORD = np.array(ORD); P = [4, 5, 9]; COMP = [1, 6, 7, 8]
WAVE = [n for n in ORD if n not in COMP]
lP = L @ W[np.ix_(ORD, P)]                                  # write factors of neurons 4, 5, 9
X, t = natural(np.random.default_rng(1212), 2_500_000)
q = F.quantities(X, t)
m = F.mask(q, "main")
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X); r = np.arange(n)
H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"]); ce = 9 - a_new
nru = q["aS"] < q["aM"]
he, h1, x1 = H[r, ce], H[r, ce + 1], X[r, ce + 1]
src = {"comparator 7": he[:, 7] * W[5, 7], "comparator 8": he[:, 8] * W[5, 8], "comparators 1, 6": he[:, [1, 6]] @ W[5, [1, 6]],
       "wave neurons": he[:, WAVE] @ W[5, WAVE], "pulse neurons": he[:, P] @ W[5, P], "next input": w[5] * x1}
pre5 = sum(src.values())
assert np.abs(np.maximum(pre5, 0) - h1[:, 5]).max() < 1e-9
A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0)])
out = [f"main case, S_t > 0, {n:,} states.  Write factors (zeta / w_4 per unit of activity) of neurons 4, 5, 9: " + " ".join(f"{v:+.4f}" for v in lP),
       f"W[5, 7] |w_7| x factor = {W[5, 7] * abs(w[7]) * lP[1]:+.2f}, W[5, 8] |w_8| x factor = {W[5, 8] * abs(w[8]) * lP[1]:+.2f}"
       "  (what neuron 5 writes per unit of (theta_n - x) of a comparator that is on)", ""]
names = list(src)
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    out.append(f"-- {kind}: e | share with neuron 5 on at t_e+1 | neuron 5's write at t_e+2, coefficients on (M_t, S_t, S_prev+), all states |"
               " the same over states with neuron 5 on, by source of its input: " + "; ".join(names) + " | neuron 9's write (all states)")
    for ee in range(1, 8):
        k = sel & (e == ee); on = k & (h1[:, 5] > 0)
        co = lambda y, kk: np.linalg.lstsq(A[kk], y[kk], rcond=None)[0]
        tot = co(lP[1] * h1[:, 5], k)
        parts = [co(lP[1] * src[s], on) for s in names]
        n9 = co(lP[2] * h1[:, 9], k)
        out.append(f"e={ee}: on {on.sum() / k.sum():.2f} | " + " ".join(f"{v:+.2f}" for v in tot) + " | "
                   + "; ".join(" ".join(f"{v:+.2f}" for v in p) for p in parts) + " | " + " ".join(f"{v:+.2f}" for v in n9))
    out.append("")
(HERE / "neuron5_channel.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
