"""Juniper, 2026-12-12: independent recomputation of Runner's threshold law (threshold_law.py), and two additions.

Main case, S_t > 0.  theta_n = W[n, :] h_(te-1) / |w_n| for the comparators n = 1, 6, 7, 8, split exactly into one piece
per mode (my own split from modes.py's LEFT / RIGHT, not basis.py) and the pulse neurons' piece.
1. Each piece regressed on (M_old, S_prev+) per e: shares of level, runner, clock, tape, fast modes + pulse neurons.
2. The clock: footprint of M_old and of S_prev+ in the clock coordinate z at e = 2 (one step after M_old arrived),
   in units of w_4.  If neuron 4's pulse alone set it, z = 1 (M_old - theta_4) by the normalisation l . W[N, 4] = 1.
   Then: propagated by lambda_clock from e = 2 (Runner's law), and from the weights alone (z = M_old - S_prev+ at e = 2).
3. The closed forms rho_n(e) and c(e) = -sum kappa_n rho_n, from the measured footprint and from the weights alone.
4. Does the pooled fit hide a dependence on when S_prev arrived?  a_n, b_n per e, split by S_prev older / younger
   than M_old.
Output: threshold_law_check.txt.   Run: python -B threshold_law_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent)); sys.path.insert(0, str(FS.parents[2] / "mechanistic-report" / "hide"))
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from common import ORD, W, w                                # noqa: E402
from modes import IS_COMPLEX, LAM, LEFT, NAMES, RIGHT       # noqa: E402

ORD = np.array(ORD); P = [4, 5, 9]; COMP = [1, 6, 7, 8]
kappa = -(np.real(LEFT["runner"]) / w[4])[[list(ORD).index(n) for n in COMP]] * w[COMP]
X, t = natural(np.random.default_rng(1216), 2_500_000)       # a different seed from Runner's (1211)
q = F.quantities(X, t)
m = F.mask(q, "main")
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X); r = np.arange(n)
H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
hp = H[r, 8 - a_new]
G = {nm: (W[np.ix_(COMP, ORD)] @ RIGHT[nm]) / np.abs(w[COMP]) for nm in NAMES}           # readout of each mode, complex (4,)
Z = {nm: hp[:, ORD] @ LEFT[nm] for nm in NAMES}
piece = {nm: (2 if IS_COMPLEX[nm] else 1) * np.real(np.multiply.outer(Z[nm], G[nm])) for nm in NAMES}
piece["pulses"] = hp[:, P] @ (W[np.ix_(COMP, P)] / np.abs(w[COMP])[:, None]).T
theta = hp @ (W[COMP] / np.abs(w[COMP])[:, None]).T
out = [f"main case, S_t > 0, {n:,} states (seed 1216).  kappa = " + " ".join(f"{v:+.2f}" for v in kappa),
       f"check: largest |sum of pieces - theta| = {np.abs(sum(piece.values()) - theta).max():.1e}", ""]
A2 = np.column_stack([Mold, Sp])
co = lambda y, k: np.linalg.lstsq(A2[k], y[k], rcond=None)[0]
GROUPS = {"level": ["level"], "runner": ["runner"], "clock": ["clock"], "tape": ["h2", "alt", "h3", "short"], "fast + pulses": ["trans", "echo", "pulses"]}
tot = {ee: co(theta, e == ee) for ee in range(1, 8)}
out.append("1. Share of rho_n (coefficient on M_old), n = 1, 6, 7, 8, by e")
for g, parts in GROUPS.items():
    out.append(f"-- {g}")
    for ee in range(1, 8):
        out.append(f"   e={ee}: " + " ".join(f"{v:6.2f}" for v in co(sum(piece[p] for p in parts), e == ee)[0]))
k2 = e == 2
zc = Z["clock"] / w[4]
fM, fS = co(np.column_stack([zc.real, zc.imag]), k2)
zM, zS = complex(*fM), complex(*fS)
zl = np.real(Z["level"]) / w[4]
lM, lS = co(zl[:, None], k2)[:, 0]
zr = np.real(Z["runner"]) / w[4]
rM, rS = co(zr[:, None], k2)[:, 0]
out += ["", "2. Footprints at e = 2 (one step after M_old arrived), coordinates in units of w_4:",
        f"   clock z = ({zM.real:+.3f} {zM.imag:+.3f}i) M_old + ({zS.real:+.3f} {zS.imag:+.3f}i) S_prev+     (neuron 4's pulse alone would give +1 M_old - 1 theta_4)",
        f"   level = {lM:+.3f} M_old {lS:+.3f} S_prev+;   runner = {rM:+.3f} M_old {rS:+.3f} S_prev+"]
lam = LAM["clock"]
Gc = 2 * w[4] * G["clock"]                                    # theta_n per unit of z (in w_4 units)
out.append("   clock share of rho_n by e: measured | propagated from the measured footprint at e = 2 | from the weights alone (z = 1 at e = 2)")
meas_c = {}
for ee in range(2, 8):
    meas_c[ee] = co(piece["clock"], e == ee)[0]
    p1 = np.real(zM * lam ** (ee - 2) * Gc); p2 = np.real(lam ** (ee - 2) * Gc)
    out.append(f"   e={ee}: " + " ".join(f"{v:6.2f}" for v in meas_c[ee]) + " | " + " ".join(f"{v:6.2f}" for v in p1) + " | " + " ".join(f"{v:6.2f}" for v in p2))
const = np.mean([tot[ee][0] - meas_c[ee] for ee in range(3, 8)], axis=0)
om = np.degrees(np.angle(lam))
out += ["", "3. Closed forms.  c_n (all but the clock, mean over e = 3..7): " + " ".join(f"{v:5.2f}" for v in const)]
for lab, z0 in (("measured footprint", zM), ("weights alone", 1 + 0j)):
    amp, ph = np.abs(z0 * Gc), np.degrees(np.angle(z0 * Gc))
    zs = (-(kappa) * z0 * Gc).sum()
    out.append(f"   {lab}: A_n = " + " ".join(f"{v:5.2f}" for v in amp) + "; peak at e = " + " ".join(f"{(2 - p / om) % (360 / om):5.2f}" for p in ph)
               + f";  c(e) = {-(kappa * const).sum():+.2f} + {abs(zs):.2f} * {abs(lam):.4f}^(e-2) cos({om:.2f} deg (e - {2 - np.degrees(np.angle(zs)) / om:.2f}))")
out.append("   c(e) = -sum kappa_n a_n: e | measured, pooled | overtaking only | new runner-up only | closed form, measured footprint | closed form, weights alone")
for ee in range(1, 8):
    row = [-(kappa * tot[ee][0]).sum(), -(kappa * co(theta, (e == ee) & ~nru)[0]).sum(), -(kappa * co(theta, (e == ee) & nru)[0]).sum()]
    if ee >= 2:
        row += [-(kappa * (const + np.real(z0 * lam ** (ee - 2) * Gc))).sum() for z0 in (zM, 1 + 0j)]
    out.append(f"   e={ee}: " + " ".join(f"{v:+6.2f}" for v in row))
age_prev = q["aSv"] - a_new                                   # age of S_prev at the event step (0 where S_prev <= 0)
has = Sp > 0
older = has & (age_prev > e)
out += ["", "4. theta_n = a_n M_old + b_n S_prev+ per e, split by when S_prev arrived (states with S_prev > 0):",
        "   e | share with S_prev older than M_old | a_n (1, 6, 7, 8) if older | if younger | b_n if older | if younger | c(e) if older, if younger"]
for ee in range(1, 8):
    k = (e == ee) & has
    ko, ky = k & older, k & ~older
    if ky.sum() < 500:
        out.append(f"   e={ee}: {ko.sum() / k.sum():.2f} | (S_prev younger than M_old in only {ky.sum()} states)")
        continue
    ao, bo = co(theta, ko); ay, by = co(theta, ky)
    out.append(f"   e={ee}: {ko.sum() / k.sum():.2f} | " + " ".join(f"{v:5.2f}" for v in ao) + " | " + " ".join(f"{v:5.2f}" for v in ay) + " | "
               + " ".join(f"{v:5.2f}" for v in bo) + " | " + " ".join(f"{v:5.2f}" for v in by) + f" | {-(kappa * ao).sum():+.2f}, {-(kappa * ay).sum():+.2f}")
(HERE / "threshold_law_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
