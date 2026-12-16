"""W6 (Runner, 2026-12-12): where the old maximum's footprint in the clock (one step after it arrived) comes from.

threshold_law.py takes the clock coordinate's coefficient on M_old at e = 2 (state h_(te-1), the old maximum one step
old) from the data.  Here that coordinate is split exactly by the update rule over the two steps s = arrival of the old
maximum and s + 1 = t_e - 1:
  z(s+1) = lambda^2 z(s-1) + lambda * [pieces of step s] + [pieces of step s+1],
pieces of a step: pulse neurons' input (from h of the step before), input x, comparators off, wave neurons off
(ReLU(z) = z - min(z, 0), as in v_fable_review/rev_write.py), with the clock's complex left vector.
Each piece is regressed on (M_old, S_prev+) over main-case states with e = 2; printed as complex coefficient on M_old.
Output: clock_footprint.txt.   Run: python -B clock_footprint.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CASE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(CASE / "mechanistic-report" / "hide")]
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import W, w                          # noqa: E402
import modes                                                # noqa: E402

ORD = np.array(modes.ORD); P = np.array([4, 5, 9]); COMP = [1, 6, 7, 8]
isc = np.isin(ORD, COMP)
lc = modes.LEFT["clock"]; lam = modes.LAM["clock"]

X, t = natural(np.random.default_rng(1212), 4_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (np.abs(q["aM"] - q["aS"]) == 2)
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X)
H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
r = np.arange(n)
a_new = np.minimum(q["aM"], q["aS"])
nru = q["aS"] < q["aM"]
Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
cs1 = 8 - a_new; cs = cs1 - 1                                # columns of steps s+1 and s
assert (cs >= 0).all()
A2 = np.column_stack([Mold, Sp])


def pieces(col):
    hp = np.where((col > 0)[:, None], H[r, np.maximum(col - 1, 0)], 0.0)
    x = X[r, col]
    pre = hp @ W[ORD].T + x[:, None] * w[ORD]
    off = pre <= 0
    return {"pulses": hp[:, P] @ (lc @ W[np.ix_(ORD, P)]), "input": (lc @ w[ORD]) * x,
            "comp off": -((off & isc) * pre) @ lc, "wave off": -((off & ~isc) * pre) @ lc}


z = lambda col: H[r, col][:, ORD] @ lc
ps, ps1 = pieces(cs), pieces(cs1)
carry = lam ** 2 * np.where(cs > 0, z(np.maximum(cs - 1, 0)), 0)
total = carry + lam * sum(ps.values()) + sum(ps1.values())
err = np.abs(total - z(cs1)).max()


def cm(y):
    cr = np.linalg.lstsq(A2, y.real, rcond=None)[0][0]; ci = np.linalg.lstsq(A2, y.imag, rcond=None)[0][0]
    return cr + 1j * ci


fmt = lambda c: f"{abs(c):6.2f} at {np.degrees(np.angle(c)):7.1f} deg"
out = [f"main case, e = 2, {n:,} states; exact split error {err:.1e}. Complex coefficient of the clock coordinate on M_old:",
       f"total z(s+1): {fmt(cm(z(cs1)))}", f"carried from before s: {fmt(cm(carry))}"]
for k, v in ps.items():
    out.append(f"step s (old maximum arrives), {k}, carried one step: {fmt(cm(lam * v))}")
for k, v in ps1.items():
    out.append(f"step s+1, {k}: {fmt(cm(v))}")
out.append("share of states with all four comparators off at step s: "
           f"{np.mean([((H[r, cs][:, COMP]) <= 0).all(1)]):.3f}")
(HERE / "clock_footprint.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))

# Prediction from the weights alone: one unit of neuron 4 writes exactly 1 into every mode coordinate (modes.py
# normalisation l_k . W[N, 4] = 1), and neuron 4 fires w4 (M_old - theta_4) at the old maximum's step, so one step later
# the clock holds w4 per unit of M_old, real in this gauge.  Its share of rho_n(e) is then Re(w4 lambda^(e-2) G_n),
# with G_n the clock part of theta_n's readout W[n, :] / |w_n| (no fitted number).
sys.path.insert(0, str(CASE / "hide" / "probes-vs-modes"))
import basis as B                                           # noqa: E402
wn = (W[COMP] / np.abs(w[COMP])[:, None]).T
gw = B.to_wq(wn)[B.IDX["clock"]]
G = gw[0] - 1j * gw[1]
meas = {2: [-0.64, 0.07, 0.23, -0.42], 3: [-0.34, 0.29, 0.20, -0.69], 4: [0.18, 0.38, 0.06, -0.64],
        5: [0.57, 0.26, -0.11, -0.25], 6: [0.63, 0.02, -0.20, 0.23], 7: [0.36, -0.22, -0.18, 0.56]}   # threshold_law.txt
out += ["", "clock share of rho_n (n = 1, 6, 7, 8): from the weights alone | measured (threshold_law.txt)"]
for ee in range(2, 8):
    pr = (w[4] * lam ** (ee - 2) * G).real
    out.append(f"e={ee}: " + " ".join(f"{v:6.2f}" for v in pr) + " | " + " ".join(f"{v:6.2f}" for v in meas[ee]))
amp = np.abs(w[4] * G); peak = (2 - np.degrees(np.angle(G)) / np.degrees(np.angle(lam))) % (360 / np.degrees(np.angle(lam)))
out.append("A_n from the weights (at e = 2): " + " ".join(f"{v:.2f}" for v in amp * abs(lam) ** 0)
           + " ; peak e_n: " + " ".join(f"{v:.2f}" for v in peak))
(HERE / "clock_footprint.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out[-9:]))
