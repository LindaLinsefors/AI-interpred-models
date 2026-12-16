"""Juniper, 2026-12-12.  Check of Runner's section 4.6 claim "the rest is a smooth dependence on S_t shaped like the
input distribution" (free_cells_generic2.py: free per cell + pdf(S_t) + S_t cdf(S_t)).

Free per cell is  zeta ~ c_M M_t + c_S S_t + c_P S_prev+  with NO constant.  For S between 0 and 2,
pdf(S) is close to (constant - curvature S^2) and S cdf(S) to (S/2 + curvature S^2), so the two terms may be doing
the work of a constant and an S^2.  Same data, cells and scoring as Runner's script; only the added columns differ.

Guess before running: a constant alone closes about half of what the two distribution terms close, and
constant + S^2 closes as much as they do.  If so, "shaped like the input distribution" is not shown by this fit
(a quadratic does it), and the simplest statement is "a constant per cell and a curvature in S_t".

Output: generic_terms_check.txt.   Run: python -B generic_terms_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path[:0] = [str(FS), str(FS.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural, y_final                      # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402
from scipy.stats import norm                                # noqa: E402

COLS = ["M", "S", "P", "1", "S^2", "pdf(S)", "S cdf(S)", "M^2", "P^2", "M S", "S P", "M P"]
SETS = {"M, S, S_prev+ (free per cell)": [0, 1, 2],
        "+ constant": [0, 1, 2, 3],
        "+ S^2": [0, 1, 2, 4],
        "+ constant, S^2": [0, 1, 2, 3, 4],
        "+ pdf(S), S cdf(S)  (Runner's)": [0, 1, 2, 5, 6],
        "+ constant, pdf(S), S cdf(S)": [0, 1, 2, 3, 5, 6],
        "+ constant, S^2, pdf(S), S cdf(S)": [0, 1, 2, 3, 4, 5, 6],
        "+ constant, all six squares and products": [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]}


def collect(seed):
    st = {}
    for s in np.random.SeedSequence(seed).spawn(8):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = F.quantities(X, t)
        m = F.mask(q, "main")
        M, S, P = q["M"], q["S"], np.maximum(q["Sv"], 0)
        A = np.column_stack([M, S, P, np.ones_like(S), S ** 2, norm.pdf(S), S * norm.cdf(S), M ** 2, P ** 2, M * S, S * P, M * P])[m]
        yc = y[m]
        cell = (q["aM"] * 10 + q["aS"])[m]
        for c in np.unique(cell):
            k = cell == c
            e = st.setdefault(int(c), [0, 0, 0.0, 0, 0.0])
            e[0] = e[0] + A[k].T @ A[k]; e[1] = e[1] + A[k].T @ yc[k]; e[2] += yc[k] @ yc[k]; e[3] += k.sum(); e[4] += yc[k].sum()
    return st


fit, test = collect(51), collect(52)


def left(keep, idx):
    rss = yy = sy = nn = 0.0
    for c, s in test.items():
        if not keep(c):
            continue
        g = fit.get(c)
        beta = np.zeros(len(idx))
        if g is not None and g[3] >= 20:
            beta = np.linalg.lstsq(g[0][np.ix_(idx, idx)] + 1e-9 * np.eye(len(idx)), g[1][idx], rcond=None)[0]
        rss += s[2] - 2 * beta @ s[1][idx] + beta @ s[0][np.ix_(idx, idx)] @ beta; yy += s[2]; sy += s[4]; nn += s[3]
    return rss / (yy - sy ** 2 / nn)


GROUPS = {"all main-case states": lambda c: True,
          "after a new runner-up": lambda c: c % 10 < c // 10,
          "after an overtaking": lambda c: c // 10 < c % 10}
BEST = {"all main-case states": 0.513, "after a new runner-up": 0.446, "after an overtaking": 0.580}   # best_possible_sv
out = ["main case, S_t > 0.  Free per cell (cell = the two ages) plus extra columns per cell; fit seed 51, test seed 52,",
       "8M states each (the samples of Runner's free_cells_generic2.py).  Variance left within the group, test set.",
       "In brackets: share closed of the gap between free per cell and the best possible "
       "(0.513 / 0.446 / 0.580%, best_possible_sv.txt).", ""]
out.append(f"{'columns per cell':44s}" + "".join(f"{g:>26s}" for g in GROUPS))
base = {g: left(k, SETS["M, S, S_prev+ (free per cell)"]) for g, k in GROUPS.items()}
for name, idx in SETS.items():
    row = f"{name:44s}"
    for g, k in GROUPS.items():
        v = left(k, idx)
        row += f"{v:15.3%} ({(base[g] - v) / (base[g] - BEST[g] / 100):5.0%})"
    out.append(row)
out += ["", "The fitted constant per cell (fit '+ constant'), in the units of zeta_runner / w_4, and the cell's mean of zeta / w_4;",
        "cells with the newer input 2 steps old.  columns: e = 1..7"]
for kn in ("new runner-up", "overtaking"):
    cs, ms = [], []
    for e in range(1, 8):
        c = (2 + e) * 10 + 2 if kn == "new runner-up" else 2 * 10 + (2 + e)
        g = fit[c]; idx = [0, 1, 2, 3]
        beta = np.linalg.lstsq(g[0][np.ix_(idx, idx)] + 1e-9 * np.eye(4), g[1][idx], rcond=None)[0]
        cs.append(beta[3]); ms.append(g[4] / g[3])
    out.append(f"{kn:14s} constant: " + " ".join(f"{v:+6.2f}" for v in cs) + "   mean: " + " ".join(f"{v:5.1f}" for v in ms))
txt = "\n".join(out)
print(txt)
(HERE / "generic_terms_check.txt").write_text(txt + "\n", encoding="utf-8")
