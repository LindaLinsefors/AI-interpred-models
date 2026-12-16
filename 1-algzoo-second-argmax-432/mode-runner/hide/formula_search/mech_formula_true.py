"""W17 (Runner, 2026-12-12; Juniper's check of 19:22): is the missing neuron-5 part of kink 7 in equation 6b an error of the
threshold law, or cancelled by something else?

Equation 6b, one free coefficient per comparator kink + M_old, S_prev+, x, a constant (all times 0.9735^a_new), fitted with
(i) theta_hat_n from equation 5a (as in mech_formula.py) and (ii) the true thresholds theta_n = W[n,:] h_(te-1) / |w_n|.
Predictions written before running (Juniper):
  (a) errors in theta_hat_7 shrink its coefficient  ->  with the true theta_7, k_7 goes to about -6.8 (kappa_7 + neuron 5);
  (b) something else at t_e+1, t_e+2 cancels neuron 5's part  ->  k_7 stays near -5.4 with the true thresholds too.
Weights predict k = +1.41, -0.20, -6.78, +2.22 (n = 1, 6, 7, 8).  Fit 4M states (seed 61), test 4M (seed 62).
Output: mech_formula_true.txt.   Run: python -B mech_formula_true.py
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
C_N = np.array([0.69, 0.79, 0.82, 0.73]); A_N = np.array([0.72, 0.40, 0.23, 0.73]); E_N = np.array([5.61, 3.86, 2.09, 7.50])
RHO1 = np.array([0.84, -0.04, 1.02, -0.03])


def data(seed, n=4_000_000):
    X, t = natural(np.random.default_rng(seed), n)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    X = X[m]; q = {k: v[m] for k, v in q.items()}
    y = y_final(X, W, w, np.array(ORD), L)
    a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
    x = np.where(nru, q["S"], q["M"]); Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
    r = C_N + A_N * 0.9509 ** (e[:, None] - 2) * np.cos(np.radians(42.75 * (e[:, None] - E_N)))
    r = np.where((e == 1)[:, None], RHO1, r)
    th_hat = r * Mold[:, None] + (1 - r) * Sp[:, None]
    h = np.zeros((len(X), 16)); hb = np.zeros((len(X), 16))
    for c in range(10):                                     # state just before the event: column 8 - a_new
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
        hb = np.where((c == 8 - a_new)[:, None], h, hb)
    th_true = hb @ (W[COMP] / np.abs(w[COMP])[:, None]).T
    d = 0.9735 ** a_new
    base = np.column_stack([Mold, Sp, x, np.ones_like(x)])
    return {k: np.column_stack([base, np.maximum(x[:, None] - th, 0)]) * d[:, None]
            for k, th in (("hat", th_hat), ("true", th_true))}, y, nru, e


Ff, yf, kf, ef = data(61)
Ft, yt, kt, et = data(62)
out = ["main case, S_t > 0; equation 6b with one coefficient per kink; columns M_old, S_prev+, x, constant, k_1, k_6, k_7, k_8",
       "weights predict k = +1.41 -0.20 -6.78 +2.22", ""]
for th in ("hat", "true"):
    for lab, sel in (("pooled", None), ("new runner-up", True), ("overtaking", False), ("new runner-up, e >= 4", "nru4")):
        if sel is None:
            sf, st = np.ones_like(kf), np.ones_like(kt)
        elif sel == "nru4":
            sf, st = kf & (ef >= 4), kt & (et >= 4)
        else:
            sf, st = kf == sel, kt == sel
        b = np.linalg.lstsq(Ff[th][sf], yf[sf], rcond=None)[0]
        v = (yt[st] - Ft[th][st] @ b).var() / yt[st].var()
        out.append(f"theta {th:4s} | {lab:22s} | left {v:.3%} | " + " ".join(f"{c:+6.2f}" for c in b))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "mech_formula_true.txt").write_text(txt + "\n", encoding="utf-8")
