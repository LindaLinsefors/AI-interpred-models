"""Is linear in Mp+, S+ per cell enough?  Per-cell least squares with richer value features (fit set), scored on the
validation set: [Mp+, S+]; + Mp-, S- (negative parts); + S+^2/Mp+, S+^3/Mp+^2 (degree-1 homogeneous in the inputs,
like y); + a constant (not homogeneous).  Uses 2 fit and 2 validation chunks of 2,000,000 states.
"""
import numpy as np

from hlib import FIT_SEEDS, VAL_SEEDS, VAR_Y, cells, data

P = lambda a: np.maximum(a, 0)
Nn = lambda a: np.minimum(a, 0)


def feats(d):
    M, S = d["Mp"], d["S"]
    r = np.where(M > 0, P(S) / np.where(M > 0, M, 1), 0)
    return np.column_stack([P(M), P(S), Nn(M), Nn(S), P(S) * r, P(S) * r ** 2, np.ones(len(M))])


SETS = {"Mp+, S+": [0, 1], "+ Mp-, S-": [0, 1, 2, 3], "+ S+^2/Mp+, S+^3/Mp+^2": [0, 1, 2, 3, 4, 5], "+ constant": [0, 1, 2, 3, 4, 5, 6]}
acc = {}
for name, seeds in (("fit", FIT_SEEDS[:2]), ("val", VAL_SEEDS[:2])):
    G, r, yy, n = np.zeros((100, 7, 7)), np.zeros((100, 7)), np.zeros(100), np.zeros(100)
    for s in seeds:
        d = data(2_000_000, s)
        c, X, y = cells(d), feats(d), d["y"]
        for k in range(100):
            g = c == k
            if g.any():
                G[k] += X[g].T @ X[g]; r[k] += X[g].T @ y[g]; yy[k] += y[g] @ y[g]; n[k] += g.sum()
    acc[name] = (G, r, yy, n)
Gf, rf, _, _ = acc["fit"]
Gv, rv, yyv, nv = acc["val"]
for name, cols in SETS.items():
    tot = 0.0
    for k in range(100):
        if nv[k] == 0 or Gf[k, 0, 0] == 0:
            tot += yyv[k]
            continue
        ix = np.ix_(cols, cols)
        th = np.linalg.lstsq(Gf[k][ix], rf[k][cols], rcond=None)[0]
        tot += yyv[k] - 2 * th @ rv[k][cols] + th @ Gv[k][ix] @ th
    print(f"per cell, {name:28s} validation left {tot / nv.sum() / VAR_Y:.4%}")
