"""W16 (Runner, 2026-12-12): Juniper's neuron-5 feedback (v_juniper/neuron5_feedback.txt, weights only) checked on states.

Main case, S_t > 0, states two steps after the event (a_new = 2, so t = t_e + 2).  Exact split of the runner coordinate:
    zeta(t_e+2) = lambda^2 zeta(t_e)                                   carry by the resting map
                + (l . W[N,5]) * piece_p of W[5,:] h(t_e), p = 12 parts   neuron 5's route, if neuron 5 is on at t_e+1
                + rest                                                  inputs x_(te+1), x_(te+2), clips, pulses 4, 9
(the rest is the difference; the split of W[5,:] h(t_e) into parts is checked to 1e-9).  Weights predict: the runner part's
neuron-5 piece is -0.403 zeta(t_e), so the carry is 0.545 zeta(t_e) instead of 0.948; the level part adds +0.883 per unit.
Printed per kind and e: the coefficients of each term on (M_t, S_t, S_prev+), and the share of states with neuron 5 on.
zeta in units of w_4.   Output: neuron5_route_state.txt.   Run: python -B neuron5_route_state.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CASE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(CASE / "hide" / "probes-vs-modes"), str(CASE / "mechanistic-report" / "hide")]
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import W, w                          # noqa: E402
import basis as B                                           # noqa: E402
import modes                                                # noqa: E402

N = [i for i in range(16) if i not in (4, 5, 9)]
lam = modes.LAM["runner"].real
ell = modes.LEFT["runner"].real                             # over N in modes' order
from common import ORD                                   # noqa: E402
ORD = np.array(ORD)
w4 = w[4]

X, t = natural(np.random.default_rng(1216), 4_000_000)
q = F.quantities(X, t)
a_new = np.minimum(q["aM"], q["aS"])
m = F.mask(q, "main") & (a_new == 2)
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X)
H = np.zeros((n, 10, 16)); P = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for c in range(10):
    pre = X[:, c, None] * w + h @ W.T
    h = np.maximum(pre, 0); H[:, c] = h; P[:, c] = pre
r = np.arange(n)
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
Sp = np.maximum(q["Sv"], 0)
he, h1, h2 = H[:, 7], H[:, 8], H[:, 9]                      # t_e, t_e+1, t_e+2 (states stored by age, final at 9)

zeta = lambda hh: hh[:, ORD] @ ell / w4                     # noqa: E731
z0, z2 = zeta(he), zeta(h2)
on5 = h1[:, 5] > 0
g5 = ell @ W[ORD, 5] / w4                                   # runner written per unit of h5 (in units of w_4)
Q = B.to_q(he)
pieces = B.pieces(Q, B.to_wq(W[5][:, None]), B.PARTS)       # pieces of W[5,:] h(t_e), each (n, 1)
assert np.abs(sum(pieces.values())[:, 0] - he @ W[5]).max() < 1e-9
route = {p: g5 * v[:, 0] for p, v in pieces.items()}
k_run = np.median(route["runner"][np.abs(z0) > 1e-6] / z0[np.abs(z0) > 1e-6])
terms = {"zeta(t_e)": z0, "lambda^2 zeta(t_e)": lam ** 2 * z0, "n5 <- runner": route["runner"],
         "n5 <- level": route["level"], "n5 <- trans+echo": route["trans"] + route["echo"],
         "n5 <- neuron 4": route["n4"], "n5 <- neurons 5, 9": route["n5"] + route["n9"],
         "n5 <- tape+clock": sum(route[p] for p in ("clock", "h2", "alt", "h3", "short"))}
n5_all = sum(route.values())
terms["rest"] = z2 - lam ** 2 * z0 - n5_all * on5
terms["zeta(t_e+2)"] = z2
A = np.column_stack([q["M"], q["S"], Sp])
out = [f"main case, S_t > 0, a_new = 2: {n:,} states (seed 1216).  Neuron 5 on at t_e+1 in {on5.mean():.4%} of them.",
       f"runner eigenvalue {lam:.4f}, lambda^2 = {lam ** 2:.4f}; neuron-5 route runner -> runner per unit of zeta(t_e): "
       f"{k_run:+.4f} (weights: -0.403); carry two steps = {lam ** 2 + k_run:.4f}",
       "", "Coefficients on (M_t, S_t, S_prev+) of each term, per kind and e (zeta in units of w_4).", ""]
for kind, km in (("new runner-up", nru), ("overtaking", ~nru)):
    for ee in range(1, 8):
        k = km & (e == ee)
        if k.sum() < 2000:
            continue
        out.append(f"-- {kind}, e = {ee} ({k.sum():,} states)")
        for name, y in terms.items():
            c = np.linalg.lstsq(A[k], y[k], rcond=None)[0]
            out.append(f"   {name:20s} " + " ".join(f"{v:+7.2f}" for v in c))
        out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "neuron5_route_state.txt").write_text(txt + "\n", encoding="utf-8")
