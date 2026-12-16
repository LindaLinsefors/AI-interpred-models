"""W10 (Runner, 2026-12-12): free per cell with and without the age of S_prev, per kind of event and gap e.

Cell = (a(M_t), a(S_t)), or (a(M_t), a(S_t), a(S_prev)) with a(S_prev) = 0 where S_prev <= 0 (as in fs_main.quantities).
In each cell zeta ~ c_M M_t + c_S S_t + c_P S_prev+, least squares.  Fit 8M states (seed 51), test 8M (seed 52).
Compare with best_possible_sv_bye.txt and best_possible_sv_age_bye.txt (best possible without / with the age).
Output: free_cells_age.txt.   Run: python -B free_cells_age.py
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


def collect(seed):
    st = {}
    for s in np.random.SeedSequence(seed).spawn(8):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = F.quantities(X, t)
        m = F.mask(q, "main")
        A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0)])[m]
        yc = y[m]
        for lab, cell in (("no age", (q["aM"] * 10 + q["aS"])[m] * 10), ("age", (q["aM"] * 10 + q["aS"])[m] * 10 + q["aSv"][m])):
            for c in np.unique(cell):
                k = cell == c
                e = st.setdefault((lab, int(c)), [0, 0, 0.0, 0, 0.0])
                e[0] = e[0] + A[k].T @ A[k]; e[1] = e[1] + A[k].T @ yc[k]; e[2] += yc[k] @ yc[k]; e[3] += k.sum(); e[4] += yc[k].sum()
    return st


fit, test = collect(51), collect(52)


def left(lab, keep):
    rss = yy = sy = nn = 0.0
    for (l, c), s in test.items():
        if l != lab or not keep(c // 10):
            continue
        g = fit.get((l, c))
        if g is None or g[3] < 20:
            beta = np.zeros(3)
        else:
            beta = np.linalg.lstsq(g[0] + 1e-9 * np.eye(3), g[1], rcond=None)[0]
        rss += s[2] - 2 * beta @ s[1] + beta @ s[0] @ beta; yy += s[2]; sy += s[4]; nn += s[3]
    return rss / (yy - sy ** 2 / nn)


out = ["main case, S_t > 0: free per cell, variance left within the group on the test set: without a(S_prev) | with a(S_prev)"]
for kn, kf in (("new runner-up", lambda c: c % 10 < c // 10), ("overtaking", lambda c: c // 10 < c % 10)):
    out.append(f"{kn}, all: {left('no age', kf):.3%} | {left('age', kf):.3%}")
    for ee in range(1, 8):
        keep = lambda c, ee=ee: kf(c) and abs(c // 10 - c % 10) == ee
        out.append(f"{kn}, e={ee}: {left('no age', keep):.3%} | {left('age', keep):.3%}")
(HERE / "free_cells_age.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
