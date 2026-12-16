"""Free per cell in the main case (S_t > 0), all and split by kind of event, with and without S_prev+ (and raw S_prev).
Cell = pair of ages (a(M_t), a(S_t)); in each cell zeta ~ c_M M_t + c_S S_t (+ c_P S_prev), least squares.
Fit on 8M states (seed 51), scored on 8M others (seed 52).  Run: python -B free_cells_main.py > free_cells_main.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fs_main as F                                                # noqa: E402
from fs_common import natural, y_final                             # noqa: E402
from runner_given_four import L, ORD, W, w                         # noqa: E402

def collect(seed):
    st = {}
    for s in np.random.SeedSequence(seed).spawn(8):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = F.quantities(X, t)
        m = F.mask(q, "main")
        A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0), np.minimum(q["Sv"], 0)])[m]
        yc, cell = y[m], (q["aM"] * 10 + q["aS"])[m]
        for c in np.unique(cell):
            k = cell == c
            e = st.setdefault(divmod(int(c), 10), [0, 0, 0.0, 0, 0.0])
            e[0] = e[0] + A[k].T @ A[k]; e[1] = e[1] + A[k].T @ yc[k]; e[2] += yc[k] @ yc[k]; e[3] += k.sum(); e[4] += yc[k].sum()
    return st

fit, test = collect(51), collect(52)
print("main case, S_t > 0: free per cell, variance left within the subset (fit / test)")
for name, keep in (("all main-case states", lambda c: True), ("after a new runner-up", lambda c: c[1] < c[0]), ("after an overtaking", lambda c: c[0] < c[1])):
    for lab, idx in (("M_t, S_t", [0, 1]), ("M_t, S_t, S_prev+", [0, 1, 2]), ("M_t, S_t, S_prev+ and S_prev- (raw S_prev)", [0, 1, 2, 3])):
        res = []
        for st_fit, st in ((fit, fit), (fit, test)):
            rss = yy = sy = nn = 0.0
            for c, s in st.items():
                if not keep(c):
                    continue
                G, b = st_fit[c][0][np.ix_(idx, idx)], st_fit[c][1][idx]
                beta = np.linalg.lstsq(G, b, rcond=None)[0]
                rss += s[2] - 2 * beta @ s[1][idx] + beta @ s[0][np.ix_(idx, idx)] @ beta; yy += s[2]; sy += s[4]; nn += s[3]
            res.append(rss / (yy - sy ** 2 / nn))
        print(f"{name}, {lab}: {res[0]:.3%} / {res[1]:.3%}")
