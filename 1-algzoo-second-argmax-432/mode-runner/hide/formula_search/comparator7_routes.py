"""W19 (Runner, 2026-12-12): why does kink 7 in equation 6b show no neuron-5 part?

Weights: when comparator 7 is off at the event it writes kappa_7 (x - theta_7), kappa_7 = -5.38, carried two steps
(x 0.948); when it is on, neuron 5 reads its activity |w_7| (theta_7 - x) and writes +1.33 per unit of x two steps
later.  So the slope d zeta(t_e+2) / d x_(t_e) should jump by  -5.38 x 0.948 - 1.33 = -6.43  (= 0.948 x -6.78) when x
crosses theta_7.  The fit (mech_formula_true.txt) found about 0.948 x -5.5 = -5.2.
Here: states two steps after a new runner-up (a_new = 2), e >= 4, by finite differences in x_(t_e) (step 1e-5), the
slope of each exact part of zeta(t_e+2) (as in neuron5_route_state.py), averaged over states with comparator 7 off and
with it on, at the same on/off pattern of comparators 1, 6, 8 and with no other neuron of N changing state under the step.
Prediction written before running: if the weights hold, the carried part differs by about -5.1 and neuron 5's readout
of neuron 7 by about -1.3 between off and on, and nothing else differs.
Result: the carried part and the readout of neuron 7 differ as predicted; what cancels is neuron 4
firing at the event step (a false new-maximum firing) in the states where comparator 7 is off.
Output: comparator7_routes.txt.   Run: python -B comparator7_routes.py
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
from common import ORD                                      # noqa: E402
import basis as B                                           # noqa: E402
import modes                                                # noqa: E402

ORD = np.array(ORD)
lam = modes.LAM["runner"].real
ell = modes.LEFT["runner"].real
w4 = w[4]
g5 = ell @ W[ORD, 5] / w4
COMP = [1, 6, 7, 8]
NEU = {"n5 <- comparator 1": [1], "n5 <- comparator 6": [6], "n5 <- comparator 7": [7], "n5 <- comparator 8": [8],
       "n5 <- other neurons of N": [i for i in ORD if i not in COMP], "n5 <- neuron 4": [4], "n5 <- neurons 5, 9": [5, 9]}


def run(X):
    H = np.zeros((len(X), 10, 16)); h = np.zeros((len(X), 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
    return H


def parts(X):
    H = run(X)
    he, h2 = H[:, 7], H[:, 9]
    z0 = he[:, ORD] @ ell / w4
    z2 = h2[:, ORD] @ ell / w4
    out = {"carried (0.948 zeta(t_e))": lam ** 2 * z0}
    n5 = 0
    for name, idx in NEU.items():
        out[name] = g5 * he[:, idx] @ W[5, idx]
        n5 = n5 + out[name]
    out["rest of the two steps"] = z2 - lam ** 2 * z0 - n5
    out["zeta(t_e+2)"] = z2
    return out, H


X, t = natural(np.random.default_rng(1219), 6_000_000)
q = F.quantities(X, t)
a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"])
m = F.mask(q, "main") & (a_new == 2) & (q["aS"] < q["aM"]) & (e >= 4)
X, e = X[m], e[m]
d = 1e-5
X2 = X.copy(); X2[:, 7] += d
P1, H1 = parts(X); P2, H2 = parts(X2)
same = ((H1 > 0) == (H2 > 0)).all(axis=(1, 2))              # no neuron changes state under the step
off = H1[:, 7, COMP] == 0                                   # comparators off at t_e, columns 1, 6, 7, 8
on5 = H1[:, 8, 5] > 0
slope = {k: (P2[k] - P1[k]) / d for k in P1}
out = [f"new runner-up, a_new = 2, e >= 4: {len(X):,} states (seed 1219); no state change under the step in {same.mean():.1%};"
       f" neuron 5 on at t_e+1 in {on5.mean():.3%}", "",
       "mean slope d(part)/d x_(t_e), by pattern of comparators (1, 6, 8) at t_e and comparator 7 off / on; last column off - on", ""]
key = off[:, [0, 1, 3]] @ np.array([4, 2, 1])
for pk in np.unique(key):
    sel_off = same & (key == pk) & off[:, 2]
    sel_on = same & (key == pk) & ~off[:, 2]
    if sel_off.sum() < 2000 or sel_on.sum() < 2000:
        continue
    lab = ", ".join(f"{n} {'off' if (pk >> (2 - i)) & 1 else 'on'}" for i, n in enumerate([1, 6, 8]))
    out.append(f"-- comparators {lab}: {sel_off.sum():,} states with 7 off, {sel_on.sum():,} with 7 on; e = 4..7 shares "
               f"off {np.bincount(e[sel_off], minlength=8)[4:] / sel_off.sum()} on {np.bincount(e[sel_on], minlength=8)[4:] / sel_on.sum()}")
    f4 = H1[:, 7, 4] > 0
    out.append(f"   neuron 4 fires at t_e (x above its threshold): 7 off {f4[sel_off].mean():.1%}, 7 on {f4[sel_on].mean():.1%}")
    for name, s in slope.items():
        a, b = s[sel_off].mean(), s[sel_on].mean()
        out.append(f"   {name:28s} off {a:+7.3f}   on {b:+7.3f}   off - on {a - b:+7.3f}")
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "comparator7_routes.txt").write_text(txt + "\n", encoding="utf-8")
