"""Runner, 2026-12-16, after Lyra's correction (eq. 18 of formula_main_case_lyra.md): the negative part of an input
below S_t averages -phi(0)/Phi(S_t), not -0.40, so the 'constant per cell' of formula_main_case.md section 4.6 should
really be (number) / Phi(S_t) per cell.  Test: free per cell + constant, + 1/Phi(S_t), + both.
PREDICTION before running: 1/Phi(S_t) closes slightly more of the gap than the constant (0.637% -> about 0.58%), and
adding the constant on top of it gains under 0.005 points.
Same samples and scoring as v_juniper/generic_terms_check.py.  Output: runner_phi_constant.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural, y_final                      # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402
from scipy.stats import norm                                # noqa: E402

SETS = {"free per cell (M, S, S_prev+)": [0, 1, 2], "+ constant": [0, 1, 2, 3], "+ 1/Phi(S_t)": [0, 1, 2, 4],
        "+ constant and 1/Phi(S_t)": [0, 1, 2, 3, 4]}

def collect(seed):
    st = {}
    for s in np.random.SeedSequence(seed).spawn(8):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = F.quantities(X, t)
        m = F.mask(q, "main")
        S = q["S"]
        A = np.column_stack([q["M"], S, np.maximum(q["Sv"], 0), np.ones_like(S), 1 / norm.cdf(S)])[m]
        yc, cell = y[m], (q["aM"] * 10 + q["aS"])[m]
        for c in np.unique(cell):
            k = cell == c
            e = st.setdefault(int(c), [0, 0, 0.0, 0, 0.0])
            e[0] = e[0] + A[k].T @ A[k]; e[1] = e[1] + A[k].T @ yc[k]; e[2] += yc[k] @ yc[k]; e[3] += k.sum(); e[4] += yc[k].sum()
    return st

fit, test = collect(51), collect(52)
out = ["main case, S_t > 0; free per cell plus extra columns per cell; fit seed 51, test seed 52 (8M each); variance left, test"]
for gname, keep in {"all": lambda c: True, "after a new runner-up": lambda c: c % 10 < c // 10,
                    "after an overtaking": lambda c: c // 10 < c % 10}.items():
    for lab, idx in SETS.items():
        rss = yy = sy = nn = 0.0
        for c, s in test.items():
            if not keep(c):
                continue
            g = fit[c]
            beta = np.linalg.lstsq(g[0][np.ix_(idx, idx)] + 1e-9 * np.eye(len(idx)), g[1][idx], rcond=None)[0]
            rss += s[2] - 2 * beta @ s[1][idx] + beta @ s[0][np.ix_(idx, idx)] @ beta; yy += s[2]; sy += s[4]; nn += s[3]
        out.append(f"{gname:22s} {lab:30s} {rss / (yy - sy ** 2 / nn):.3%}")
print("\n".join(out)); (HERE / "runner_phi_constant.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
