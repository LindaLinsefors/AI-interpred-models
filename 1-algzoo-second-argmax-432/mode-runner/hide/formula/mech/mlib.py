"""Helpers for the mechanistic formula search (runner coordinate y = zeta_runner / w_4).

Every model here is linear in Mp+ and S+ with coefficients that depend only on the cell (aMp, aS):
    y ~ A(aMp, aS) Mp+ + B(aMp, aS) S+.
The squared error then splits by cell, and six sums per cell are sufficient statistics.  A model is fitted by
weighted least squares on the free per-cell estimates (A^, B^) with the cell's Gram matrix as weight, which is
the same as least squares on the states.  Fitting uses seed 3, model choice seed 4 (never the bench, seed 2).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fdata import bench, data, lack, report     # noqa: E402,F401

VAR_Y = 16.475
LAM = 0.9735                                   # eigenvalue of the runner mode (fixed by the weights, not fitted)
OMEGA = 42.75                                  # clock angle per step, degrees (eigenvalue of the clock mode)
CACHE = Path(r"C:\Users\linda\AppData\Local\Temp\claude\0c13cd028550ec56\23e260f3-210f-464f-9496-0871fee90061\scratchpad")
P = lambda a: np.maximum(a, 0)
AM, AS = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")     # cell grid: AM[i, j] = i = aMp, AS[i, j] = j = aS


def cell_stats(n, seed):
    """Sufficient statistics per cell (10 x 10, index [aMp, aS]) from n natural states of seed `seed` (cached)."""
    path = CACHE / f"cells_{n}_{seed}.npz"
    if path.exists():
        return dict(np.load(path))
    d = data(n, seed)
    M, S, y = P(d["Mp"]), P(d["S"]), d["y"]
    idx = d["aMp"] * 10 + d["aS"]
    s = {k: np.bincount(idx, v, 100).reshape(10, 10) for k, v in
         dict(n=np.ones_like(y), yy=y * y, yM=y * M, yS=y * S, MM=M * M, MS=M * S, SS=S * S).items()}
    np.savez(path, **s)
    return s


def sse(s, A, B):
    """Sum of squared errors of y ~ A Mp+ + B S+ per cell."""
    return s["yy"] - 2 * A * s["yM"] - 2 * B * s["yS"] + A * A * s["MM"] + 2 * A * B * s["MS"] + B * B * s["SS"]


def mse(s, A, B, mask=None):
    m = s["n"] > 0 if mask is None else (s["n"] > 0) & mask
    return np.nansum(np.where(m, sse(s, A, B), 0)) / s["n"][m].sum()


def free(s, min_n=50):
    """Free per-cell least squares (A^, B^); on the diagonal (S = Mp) only A, with B = 0."""
    A, B = np.full((10, 10), np.nan), np.full((10, 10), np.nan)
    for i in range(1, 10):
        for j in range(0, 10):
            if s["n"][i, j] < min_n:
                continue
            if i == j:                                                      # S = Mp: Mp+ = S+, one coefficient
                A[i, j], B[i, j] = s["yM"][i, j] / s["MM"][i, j], 0.0
            else:
                G = np.array([[s["MM"][i, j], s["MS"][i, j]], [s["MS"][i, j], s["SS"][i, j]]])
                A[i, j], B[i, j] = np.linalg.solve(G, [s["yM"][i, j], s["yS"][i, j]])
    return A, B


def fit(model, theta0, s, **kw):
    """Least squares of a model theta -> (A, B) (10 x 10 each) on the cell statistics s.  Returns theta, MSE."""
    ok = s["n"] > 0
    Af, Bf = free(s, 1)
    diag = AM == AS
    # residuals: sqrt of the cell's quadratic form around its free estimate
    G = np.stack([np.stack([s["MM"], s["MS"]], -1), np.stack([s["MS"], s["SS"]], -1)], -2)
    G[diag] = 0
    G[diag, 0, 0] = s["MM"][diag]                                             # diagonal: one coefficient on Mp+ = S+
    G[~ok] = np.eye(2) * 1e-12
    L = np.linalg.cholesky(G + np.eye(2) * 1e-12)
    Bf = np.where(diag, 0, Bf)

    def res(th):
        A, B = model(th)
        dA, dB = np.where(ok, np.where(diag, A + B, A) - Af, 0), np.where(ok & ~diag, B - Bf, 0)
        r = L[..., 0, 0] * dA + L[..., 1, 0] * dB, L[..., 1, 1] * dB    # L^T (dA, dB)
        return np.concatenate([r[0][ok], r[1][ok]]) / np.sqrt(s["n"].sum())
    out = least_squares(res, theta0, **kw)
    A, B = model(out.x)
    return out.x, mse(s, A, B)


def predict(A, B, q):
    """Prediction for states q (dict with Mp, S, aMp, aS) from cell tables A, B (on the diagonal S = Mp)."""
    return A[q["aMp"], q["aS"]] * P(q["Mp"]) + B[q["aMp"], q["aS"]] * P(q["S"])


def free_se(s, min_n=50):
    """Standard errors of the free per-cell estimates."""
    A, B = free(s, min_n)
    sA, sB = np.full((10, 10), np.nan), np.full((10, 10), np.nan)
    for i in range(1, 10):
        for j in range(10):
            if np.isnan(A[i, j]):
                continue
            r = sse(s, A, B)[i, j] / (s["n"][i, j] - 2)
            if i == j:
                sA[i, j] = np.sqrt(r / s["MM"][i, j])
            else:
                C = r * np.linalg.inv(np.array([[s["MM"][i, j], s["MS"][i, j]], [s["MS"][i, j], s["SS"][i, j]]]))
                sA[i, j], sB[i, j] = np.sqrt(C[0, 0]), np.sqrt(C[1, 1])
    return sA, sB


def configs():
    """Masks on the cell grid: diag (x_t new maximum), after (aS < aMp), before (aS > aMp); valid cells only."""
    valid = (AM >= 1)
    return dict(diag=valid & (AM == AS), after=valid & (AS < AM), before=valid & (AS > AM))


def em():
    """e = age of the maximum at the event that made the pair (|aS - aMp|, or aMp on the diagonal); m = steps since."""
    e = np.where(AM == AS, AM, np.abs(AS - AM)).astype(float)
    m = np.minimum(AS, AM).astype(float)
    m = np.where(AM == AS, 0.0, m)
    return e, m
