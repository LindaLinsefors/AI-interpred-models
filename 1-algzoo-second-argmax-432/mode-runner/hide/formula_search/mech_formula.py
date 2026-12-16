"""W8 (Runner, 2026-12-12; Juniper's suggestion): a formula for the main case built from the mechanism, scored like the others.

zeta(t) = 0.9735^(a_new) * [ alpha_M M_old + alpha_P S_prev+                    (carried from before the event)
                             + sum_n kappa_n (x - theta_hat_n)+                  (comparators off at the event, kappa from the weights)
                             + beta_7 (theta_hat_7 - x)+ + beta_8 (theta_hat_8 - x)+   (neuron 5, two steps later)
                             + gamma x ]                                          (neuron 4/5 route for the new value)
x = the newer input, M_old = maximum before the event, theta_hat_n = rho_n(e) M_old + (1 - rho_n(e)) S_prev+.
rho_n(e): equation 5a of formula_main_case.md for e >= 2 (A_n, e_n from the weights, c_n measured), the measured
regression value at e = 1.  Fitted numbers: alpha_M, alpha_P, beta_7, beta_8, gamma, and an overall factor on the kappa
sum (6), pooled or per kind of event (12).  Fit 4M states (seed 61), test 4M (seed 62).
Output: mech_formula.txt.   Run: python -B mech_formula.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural, y_final                      # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402

COMP = [1, 6, 7, 8]
lfull = np.zeros(16); lfull[np.array(ORD)] = L
KAPPA = -lfull[COMP] * w[COMP]
C_N = np.array([0.69, 0.79, 0.82, 0.73]); A_N = np.array([0.72, 0.40, 0.23, 0.73]); E_N = np.array([5.61, 3.86, 2.09, 7.50])
RHO1 = np.array([0.84, -0.04, 1.02, -0.03])                 # measured at e = 1 (threshold_law.txt)


def rho(e):
    r = C_N + A_N * 0.9509 ** (e[:, None] - 2) * np.cos(np.radians(42.75 * (e[:, None] - E_N)))
    return np.where((e == 1)[:, None], RHO1, r)


def data(seed, n=4_000_000):
    X, t = natural(np.random.default_rng(seed), n)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    y = y_final(X[m], W, w, np.array(ORD), L)
    q = {k: v[m] for k, v in q.items()}
    a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"])
    nru = q["aS"] < q["aM"]
    x = np.where(nru, q["S"], q["M"]); Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
    r = rho(e)
    th = r * Mold[:, None] + (1 - r) * Sp[:, None]
    d = 0.9735 ** a_new
    feats = np.column_stack([Mold, Sp, np.maximum(x[:, None] - th, 0) @ KAPPA,
                             np.maximum(th[:, 2] - x, 0), np.maximum(th[:, 3] - x, 0), x,
                             np.maximum(x[:, None] - th, 0), np.ones_like(x)]) * d[:, None]
    return feats, y, nru, e


Ff, yf, kf, ef = data(61)
Ft, yt, kt, et = data(62)
out = ["main case, S_t > 0; variance left on the test set (fit on another 4M states)",
       "features: M_old, S_prev+, sum kappa_n (x - theta_hat_n)+, (theta_hat_7 - x)+, (theta_hat_8 - x)+, x; all times 0.9735^a_new"]


def score(cols, split):
    pred = np.zeros_like(yt)
    coefs = []
    for k in ([True, False] if split else [None]):
        sf = np.ones_like(kf) if k is None else kf == k
        st = np.ones_like(kt) if k is None else kt == k
        b = np.linalg.lstsq(Ff[sf][:, cols], yf[sf], rcond=None)[0]
        pred[st] = Ft[st][:, cols] @ b
        coefs.append(b)
    res = yt - pred
    return res.var() / yt.var(), coefs, res


for lab, cols in (("carry only (M_old, S_prev+)", [0, 1]), ("+ comparators at the event", [0, 1, 2]),
                  ("+ neuron 5 two steps later", [0, 1, 2, 3, 4]), ("+ x", [0, 1, 2, 3, 4, 5])):
    for split in (False, True):
        v, co, res = score(cols, split)
        out.append(f"{lab}{', per kind' if split else ''}: {v:.3%}  ({len(cols) * (2 if split else 1)} numbers)  coef "
                   + " | ".join(" ".join(f"{c:+.2f}" for c in b) for b in co))
# weights fixed from the network: kappa factor 1, neuron 5's -1.33 and -1.78; fitted alpha_M, alpha_P, gamma only
fixed = Ff[:, 2] - 1.33 * Ff[:, 3] - 1.78 * Ff[:, 4], Ft[:, 2] - 1.33 * Ft[:, 3] - 1.78 * Ft[:, 4]
for split in (False, True):
    pred = np.zeros_like(yt); co = []
    for k in ([True, False] if split else [None]):
        sf = np.ones_like(kf) if k is None else kf == k
        st = np.ones_like(kt) if k is None else kt == k
        b = np.linalg.lstsq(Ff[sf][:, [0, 1, 5]], (yf - fixed[0])[sf], rcond=None)[0]
        pred[st] = Ft[st][:, [0, 1, 5]] @ b + fixed[1][st]; co.append(b)
    out.append(f"weights fixed (kappa, neuron 5 -1.33, -1.78), fitted alpha_M, alpha_P, gamma{', per kind' if split else ''}: "
               f"{(yt - pred).var() / yt.var():.3%} ({3 * (2 if split else 1)} numbers) coef " + " | ".join(" ".join(f"{c:+.2f}" for c in b) for b in co))
# Juniper 12-12 (v_juniper/neuron5_feedback.txt): s and beta are not separately identified, because
# (theta - x)+ = (x - theta)+ - (x - theta).  Identified form: one free coefficient per comparator kink.  Predicted from the
# weights (in units of 0.9735^a_new): kappa_n + beta_n / 0.9735^2 = +1.41, -0.20, -5.38 - 1.40 = -6.78, +4.10 - 1.88 = +2.22.
# Also a constant (times 0.9735^a_new): the conditional mean need not be homogeneous in the allowed values (Juniper).
for lab, cols in (("one free coefficient per kink: M_old, S_prev+, x, 4 kinks", [0, 1, 5, 6, 7, 8, 9]),
                  ("the same + a constant", [0, 1, 5, 6, 7, 8, 9, 10])):
    for split in (False, True):
        v, co, res = score(cols, split)
        out.append(f"{lab}{', per kind' if split else ''}: {v:.3%}  ({len(cols) * (2 if split else 1)} numbers)  coef "
                   + " | ".join(" ".join(f"{c:+.2f}" for c in b) for b in co))
out.append("predicted kink coefficients (n = 1, 6, 7, 8) from the weights: +1.41 -0.20 -6.78 +2.22")
v, co, res = score([0, 1, 5, 6, 7, 8, 9, 10], True)
out.append("per e (full model, per kind): variance of the residual / variance of zeta within (kind, e)")
for kn, k in (("new runner-up", True), ("overtaking", False)):
    out.append(kn + ": " + " ".join(f"e={ee} {res[(kt == k) & (et == ee)].var() / yt[(kt == k) & (et == ee)].var():.2%}" for ee in range(1, 8)))
out.append("compare: best possible 0.513%, free per cell 0.637%, share form (16 numbers) 0.87%, eq 2 tables (42) 0.66%")
(HERE / "mech_formula.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
