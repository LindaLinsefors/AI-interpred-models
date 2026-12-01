"""How much is there beyond 'linear in Mp+, S+ per cell'?  Per-cell least squares with extra features
(negative parts, intercept, S+^2/Mp+ ...), fit seed 3 (4M), validation seed 4 (2M), as a share of Var(y)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import VAR_Y, data    # noqa: E402

d3, d4 = data(4_000_000, 3), data(2_000_000, 4)
P = lambda v: np.maximum(v, 0)


def feats(d, kind):
    M, S = P(d["Mp"]), P(d["S"])
    cols = [M, S]
    if kind >= 1:
        cols += [np.minimum(d["Mp"], 0), np.minimum(d["S"], 0), np.ones_like(M)]
    if kind >= 2:
        r = np.where(M > 0, S / np.maximum(M, 1e-9), 0)
        cols += [S * r, M * r * r, np.where(M > 0, S * S / np.maximum(M, 1e-9) ** 2 * S, 0)]
    return np.column_stack(cols)


for kind, lab in ((0, "Mp+, S+"), (1, "+ Mp-, S-, 1"), (2, "+ S+ r, Mp+ r^2, S+ r^2  (r = S+/Mp+)")):
    sse, n = 0.0, 0
    X3, X4 = feats(d3, kind), feats(d4, kind)
    c3, c4 = d3["aMp"] * 10 + d3["aS"], d4["aMp"] * 10 + d4["aS"]
    for c in np.unique(c3):
        g3, g4 = c3 == c, c4 == c
        diag = (c // 10) == (c % 10)
        cols = [0] + list(range(2, X3.shape[1])) if diag else list(range(X3.shape[1]))
        if kind >= 1 and diag:
            cols = [j for j in cols if j != 3]          # S- = Mp- on the diagonal
        coef = np.linalg.lstsq(X3[g3][:, cols], d3["y"][g3], rcond=None)[0]
        sse += np.sum((d4["y"][g4] - X4[g4][:, cols] @ coef) ** 2)
    print(f"per cell, {lab:42s}: validation {sse / len(d4['y']) / VAR_Y:.3%}")
