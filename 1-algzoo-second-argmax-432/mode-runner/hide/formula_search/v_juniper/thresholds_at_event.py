"""Juniper, 2026-12-11: where the comparator thresholds sit at the event step, and what the two steps after it add.

Main case, S_t > 0.  Event step t_e = arrival of the newer of M_t, S_t; x = that input; M_old = the maximum just
before it (M_t after a new runner-up, S_t after an overtaking); S_prev+ = the runner-up just before it, clipped at 0.

A. Comparator n (1, 6, 7, 8) is on when x < theta_n, theta_n = W[n, :] h_(te-1) / |w_n|.  Its "off" piece of the
   runner coordinate (rev_write.py) is kappa_n (x - theta_n)_+ with kappa_n = -l_n w_n.  Printed per kind and e:
   the identity check, the median position rho_n = (theta_n - S_prev+) / (M_old - S_prev+) of each threshold
   (0 = at the previous runner-up, 1 = at the old maximum), the share of states with x above it, and the regression
   theta_n ~ a_n M_old + b_n S_prev+.
B. Coefficients of zeta on (M_t, S_t, S_prev+) at t_e, t_e + 1, t_e + 2, and the pieces of the two later steps
   (pulse neurons' input, comparators off, wave neurons off), each regressed on the same three values.
Output: thresholds_at_event.txt.   Run: python -B thresholds_at_event.py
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

ORD = np.array(ORD); P = np.array([4, 5, 9]); COMP = [1, 6, 7, 8]
isc = np.isin(ORD, COMP)
lfull = np.zeros(16); lfull[ORD] = L
kappa = -lfull[COMP] * w[COMP]
out = []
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
ce = 9 - a_new
nru = q["aS"] < q["aM"]
Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
A = np.column_stack([q["M"], q["S"], Sp])
lam = 0.97349


def pieces(col):
    """Exact pieces of zeta at column col (per state): carry, pulses, input, comparators off, wave off."""
    hp, x = H[r, col - 1], X[r, col]
    pre = hp @ W[ORD].T + x[:, None] * w[ORD]
    off = pre <= 0
    return {"carry": lam * (hp[:, ORD] @ L), "pulses": hp[:, P] @ (L @ W[np.ix_(ORD, P)]), "input": (L @ w[ORD]) * x,
            "comp off": -((off & isc) * pre) @ L, "wave off": -((off & ~isc) * pre) @ L}, hp, x


pe, hp, x = pieces(ce)
theta = hp @ W[COMP].T / np.abs(w[COMP])
ident = (np.maximum(x[:, None] - theta, 0) * kappa).sum(1)
out += [f"main case, S_t > 0, {n:,} states.  kappa_n = -l_n w_n for comparators 1, 6, 7, 8: " + " ".join(f"{k:+.2f}" for k in kappa)
        + f"  (sum {kappa.sum():+.2f}); w_n: " + " ".join(f"{v:+.2f}" for v in w[COMP]),
        f"identity check: largest |comparator piece - sum_n kappa_n (x - theta_n)_+| = {np.abs(ident - pe['comp off']).max():.1e}", ""]
gap = Mold - Sp
rho = (theta - Sp[:, None]) / gap[:, None]
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    out += [f"-- {kind}.  Per e: median rho_n of thresholds 1, 6, 7, 8 (0 = S_prev+, 1 = old maximum) | share of states with x above each"
            " | regression theta_n = a_n M_old + b_n S_prev+: a_n; b_n; R2"]
    for ee in range(1, 8):
        k = sel & (e == ee)
        med = np.median(rho[k], 0); above = (x[k, None] > theta[k]).mean(0)
        B = np.column_stack([Mold[k], Sp[k]])
        co = np.linalg.lstsq(B, theta[k], rcond=None)[0]
        r2 = 1 - ((theta[k] - B @ co) ** 2).sum(0) / ((theta[k] - theta[k].mean(0)) ** 2).sum(0)
        c_pred = -(kappa * co[0]).sum()
        out.append(f"e={ee}: rho " + " ".join(f"{v:5.2f}" for v in med) + " | above " + " ".join(f"{v:4.2f}" for v in above)
                   + " | a " + " ".join(f"{v:5.2f}" for v in co[0]) + " ; b " + " ".join(f"{v:5.2f}" for v in co[1])
                   + " ; R2 " + " ".join(f"{v:4.2f}" for v in r2) + f" | -sum kappa_n a_n = {c_pred:+.2f}")
    if kind == "new runner-up":
        out.append("   position of the new runner-up, (S_t - S_prev+)/(M_t - S_prev+): quartiles "
                   + " ".join(f"{v:.2f}" for v in np.quantile(((q['S'] - Sp) / gap)[sel], [0.25, 0.5, 0.75])))
    out.append("")

# B. the two steps after the event
p1, _, _ = pieces(ce + 1)
p2, _, _ = pieces(ce + 2)
z0, z1, z2 = (H[r, ce + j][:, ORD] @ L for j in (0, 1, 2))
names = ["pulses", "comp off", "wave off", "input"]
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    for vi, vname in ((1, "S_t"), (2, "S_prev+"), (0, "M_t")):
        out.append(f"-- {kind}, coefficient of {vname}: e | zeta at t_e, t_e+1, t_e+2 | step t_e+1: " + ", ".join(names)
                   + " | step t_e+2: " + ", ".join(names))
        for ee in range(1, 8):
            k = sel & (e == ee)
            co = lambda y: np.linalg.lstsq(A[k], y[k], rcond=None)[0][vi]
            out.append(f"e={ee}: {co(z0):6.2f} {co(z1):6.2f} {co(z2):6.2f} | " + " ".join(f"{co(p1[p]):6.2f}" for p in names)
                       + " | " + " ".join(f"{co(p2[p]):6.2f}" for p in names))
    out.append("")
(HERE / "thresholds_at_event.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
