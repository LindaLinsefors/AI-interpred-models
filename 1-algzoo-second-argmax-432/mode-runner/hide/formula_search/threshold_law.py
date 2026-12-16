"""W1 (Runner, 2026-12-12): a law for where the comparator thresholds sit at the event step.

Main case, S_t > 0 (as in v_juniper/thresholds_at_event.py, same seed).  At the event step t_e the threshold of
comparator n is theta_n = W[n, :] h_(te-1) / |w_n|, exactly linear in the state before the event.  Split that state
exactly into its 12 parts (nine modes + pulse neurons 4, 5, 9; hide/probes-vs-modes/basis.py) and regress each part's
piece of theta_n on (M_old, S_prev+) per gap e.  The coefficient on M_old is the part's share of
rho_n(e) (rho = a_n when a_n + b_n = 1).

Prediction ("resting map"): each mode's footprint of M_old, measured one step after the old maximum arrived
(age 1, i.e. e = 2), is carried to later ages by its eigenvalue only:  a_part(e) = Re(g_part c_part lambda^(e-2)).
Printed: measured a_n(e) by part, the prediction from age 1, and the summed prediction against the measured total.
Output: threshold_law.txt.   Run: python -B threshold_law.py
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

COMP = [1, 6, 7, 8]
GROUPS = {"level": ["level"], "runner": ["runner"], "clock": ["clock"], "tape": ["h2", "alt", "h3", "short"],
          "fast+pulses": ["trans", "echo", "n4", "n5", "n9"]}

X, t = natural(np.random.default_rng(1211), 2_500_000)
q = F.quantities(X, t)
m = F.mask(q, "main")
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X)
H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
r = np.arange(n)
a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"])
nru = q["aS"] < q["aM"]
Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
hp = H[r, 8 - a_new]                                         # state just before the event
Q = B.to_q(hp)
wn = (W[COMP] / np.abs(w[COMP])[:, None]).T                  # (16, 4) readouts theta_n = wn . h
WQ = B.to_wq(wn)
theta = hp @ wn
pieces = B.pieces(Q, WQ, B.PARTS)
assert np.abs(sum(pieces.values()) - theta).max() < 1e-9
A2 = np.column_stack([Mold, Sp])
out = [f"main case, S_t > 0, {n:,} states (both kinds pooled; the state before the event depends only on M_old, S_prev and"
       " the ages).", "Coefficient a_n on M_old of each piece of theta_n, n = 1, 6, 7, 8 (rho_n = a_n when a_n + b_n = 1).", ""]


def coef(y, k):
    return np.linalg.lstsq(A2[k], y[k], rcond=None)[0]       # (2, 4)


meas = {}
tot = {}
for ee in range(1, 8):
    k = e == ee
    tot[ee] = coef(theta, k)
    for p in B.PARTS:
        meas[p, ee] = coef(pieces[p], k)[0]
out.append("e | total a_n (1, 6, 7, 8) | total b_n | a_n + b_n")
for ee in range(1, 8):
    a, b = tot[ee]
    out.append(f"{ee} | " + " ".join(f"{v:6.2f}" for v in a) + " | " + " ".join(f"{v:6.2f}" for v in b)
               + " | " + " ".join(f"{v:5.2f}" for v in a + b))
out.append("")
for g, parts in GROUPS.items():
    out.append(f"-- {g}: measured a_n by e (1, 6, 7, 8)")
    for ee in range(1, 8):
        out.append(f"{ee} | " + " ".join(f"{v:6.2f}" for v in sum(meas[p, ee] for p in parts)))
out.append("")

# resting-map prediction from age 1 (e = 2): each mode's complex coordinate per unit M_old, propagated by lambda.
k2 = e == 2
pred = {ee: np.zeros(4) for ee in range(2, 8)}
for nm in modes.NAMES:
    cols = B.IDX[nm]
    cq = np.linalg.lstsq(A2[k2], Q[k2][:, cols], rcond=None)[0][0]   # footprint of M_old in this mode's coordinates
    z = cq[0] + 1j * cq[1] if modes.IS_COMPLEX[nm] else complex(cq[0])
    gw = WQ[cols]                                                     # (1 or 2, 4)
    for ee in range(2, 8):
        zz = z * modes.LAM[nm] ** (ee - 2)
        v = np.array([zz.real, zz.imag]) if modes.IS_COMPLEX[nm] else np.array([zz.real])
        pred[ee] += v @ gw
        if nm == "clock":
            out.append(f"clock, e={ee}: predicted " + " ".join(f"{x:6.2f}" for x in v @ gw) + " | measured "
                       + " ".join(f"{x:6.2f}" for x in meas['clock', ee]))
out.append("")
out.append("e | measured total a_n (1, 6, 7, 8) | modes only, measured | resting-map prediction from e = 2 (modes only)")
for ee in range(2, 8):
    mm = sum(meas[p, ee] for p in modes.NAMES)
    out.append(f"{ee} | " + " ".join(f"{v:6.2f}" for v in tot[ee][0]) + " | " + " ".join(f"{v:6.2f}" for v in mm)
               + " | " + " ".join(f"{v:6.2f}" for v in pred[ee]))
(HERE / "threshold_law.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))

# The law in closed form: rho_n(e) ~ c_n + Re(g_n z lambda^(e-2)) = c_n + A_n 0.951^(e-2) cos(42.75 deg (e-2) + phi_n),
# and the overtaking write it implies, c(e) = -sum_n kappa_n rho_n (all four comparators off).
from runner_given_four import L, ORD                         # noqa: E402
lfull = np.zeros(16); lfull[np.array(ORD)] = L
kappa = -lfull[COMP] * w[COMP]
cols = B.IDX["clock"]
cq = np.linalg.lstsq(A2[k2], Q[k2][:, cols], rcond=None)[0][0]
zc = (cq[0] + 1j * cq[1])
gcomplex = WQ[cols[0]] - 1j * WQ[cols[1]]                    # Re(z g) = zr gr - zi gi'  with g = gr - i gi'
amp = np.abs(zc * gcomplex); ph = np.degrees(np.angle(zc * gcomplex))
lam = modes.LAM["clock"]; om = np.degrees(np.angle(lam))
const = np.mean([tot[ee][0] - meas["clock", ee] for ee in range(3, 8)], axis=0)
out += ["", f"closed form for e >= 2: rho_n(e) = c_n + A_n |lambda|^(e-2) cos({om:.2f} deg (e-2) + phi_n), |lambda| = {abs(lam):.4f}",
        "  c_n (everything but the clock, mean over e = 3..7): " + " ".join(f"{v:5.2f}" for v in const),
        "  A_n: " + " ".join(f"{v:5.2f}" for v in amp) + " ;  phi_n (deg): " + " ".join(f"{v:6.1f}" for v in ph),
        f"overtaking write c(e) = -sum kappa_n rho_n, kappa = " + " ".join(f"{v:+.2f}" for v in kappa),
        "e | from measured rho (regression a_n) | from the closed form"]
for ee in range(2, 8):
    rho_cf = const + amp * abs(lam) ** (ee - 2) * np.cos(np.radians(om * (ee - 2) + ph))
    out.append(f"{ee} | {-(kappa * tot[ee][0]).sum():+.2f} | {-(kappa * rho_cf).sum():+.2f}")
zsum = (-(kappa) * gcomplex).sum() * zc
out.append(f"closed form of c(e): {-(kappa * const).sum():+.2f} + {abs(zsum):.2f} * {abs(lam):.4f}^(e-2) cos({om:.2f} deg (e-2) "
           f"+ {np.degrees(np.angle(zsum)):.1f} deg)")
(HERE / "threshold_law.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out[-12:]))
