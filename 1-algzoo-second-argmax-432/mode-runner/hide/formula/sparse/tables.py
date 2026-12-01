"""Free coefficients per cell, arranged by family (after; before, with the diagonal as before m = 0), m (rows) and
e (columns).  Fit y = A Mp+ + B S+ in every cell on the training statistics (on the diagonal only A Mp+, since S = Mp).
Run:  python -B tables.py > tables.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib import A as AG      # noqa: E402

s = np.load(HERE / "stats.npz")
G, r, n = s["train_G"], s["train_r"], s["train_n"]
np.set_printoptions(precision=2, suppress=True, linewidth=200)


def table(fam, which):
    T = np.full((9, 10), np.nan)
    for c in range(90):
        e, m = AG["e"][c], AG["m"][c]
        in_fam = AG["after"][c] if fam == "after" else (AG["before"][c] or AG["diag"][c])
        if not in_fam or n[c] < 1000:
            continue
        k = [0] if AG["diag"][c] else [0, 1]
        coef = np.linalg.solve(G[c][np.ix_(k, k)], r[c][k])
        T[m, e] = coef[0] if which == "A" else (coef[1] if len(k) > 1 else np.nan)
    return T[:, 1:]


for fam in ("after", "before"):
    for which in ("A", "B"):
        print(f"\n{fam}: {which} = coefficient of {'Mp+' if which == 'A' else 'S+'}   rows m = 0..8, columns e = 1..9"
              + ("   (row m = 0 of 'before' is the diagonal, where A is the coefficient of Mp+ = S+)" if fam == "before" and which == "A" else ""))
        print(table(fam, which))
print("\nnumber of training states per cell, after / before (rows m, columns e)")
for fam in ("after", "before"):
    N = np.zeros((9, 10), int)
    for c in range(90):
        if (AG["after"][c] if fam == "after" else (AG["before"][c] or AG["diag"][c])):
            N[AG["m"][c], AG["e"][c]] = n[c]
    print(N[:, 1:])
