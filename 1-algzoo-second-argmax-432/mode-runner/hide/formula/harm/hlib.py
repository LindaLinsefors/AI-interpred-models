"""Fitting from per-cell sufficient statistics, for formulas y ~ A(cell) Mp+ + B(cell) S+ with cell = (aMp, aS).

For such a formula the squared error of every state depends on the state only through its cell and
(Mp+^2, Mp+ S+, S+^2, y Mp+, y S+, y^2), so the sums of these per cell give the exact squared error of any A, B.
Fit set: seeds 3, 13, 23, 33; validation set: seeds 4, 14, 24, 34 (2,000,000 states each; seed 2 is the bench).
Cell index c = 10 aMp + aS (aMp = 1..9, aS = 0..9).  On the diagonal (aS = aMp) S = Mp, so only A is used there.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fdata import bench, data, lack, report     # noqa: E402,F401

CACHE = Path(r"C:\Users\linda\AppData\Local\Temp\claude\0c13cd028550ec56\23e260f3-210f-464f-9496-0871fee90061\scratchpad")
VAR_Y = 16.475
FIT_SEEDS, VAL_SEEDS = (3, 13, 23, 33), (4, 14, 24, 34)
P = lambda a: np.maximum(a, 0)
KEYS = ("n", "mm", "ms", "ss", "ym", "ys", "yy")

# ---- cell geometry
aMp = np.repeat(np.arange(10), 10)
aS = np.tile(np.arange(10), 10)
diag, after, before = (aS == aMp) & (aMp > 0), (aS < aMp), (aS > aMp) & (aMp > 0)
e = np.where(diag, aMp, np.abs(aS - aMp))           # age of the then-maximum at the event that made the current pair
m = np.where(diag, 0, np.minimum(aS, aMp))           # steps since that event
dsg = np.where(diag, aMp, aS - aMp)                  # signed aS - aM, aM = age of M_t (0 on the diagonal)
GROUPS = {"diag": diag, "after m=0": after & (m == 0), "after m=1": after & (m == 1), "after m>=2": after & (m >= 2),
          "before m=1": before & (m == 1), "before m>=2": before & (m >= 2)}
CONF = {"new max (aS = aMp)": diag, "new runner-up (aS = 0)": after & (aS == 0),
        "after (0 < aS < aMp)": after & (aS > 0), "before (aS > aMp)": before}
PHI = np.radians(np.array([np.nan, 0, 36, 79, 123, 166, 209, 251, 294, 338]))   # clock phase law, report_v2 section 5


def cells(q):
    return q["aMp"] * 10 + q["aS"]


def stats(seeds, n=2_000_000):
    """Per-cell sums over the states of data(n, s) for s in seeds (cached in the scratchpad)."""
    path = CACHE / f"cellstats_{'_'.join(map(str, seeds))}_{n}.npz"
    if path.exists():
        return dict(np.load(path))
    acc = {k: np.zeros(100) for k in KEYS}
    for s in seeds:
        d = data(n, s)
        c, M, S, y = cells(d), P(d["Mp"]), P(d["S"]), d["y"]
        for k, v in zip(KEYS, (np.ones_like(y), M * M, M * S, S * S, y * M, y * S, y * y)):
            acc[k] += np.bincount(c, v, 100)
    np.savez(path, **acc)
    return acc


def rss_cells(A, B, st):
    """Squared error per cell of y ~ A[c] Mp+ + B[c] S+ (B ignored on the diagonal)."""
    B = np.where(diag, 0.0, B)
    return st["yy"] - 2 * (A * st["ym"] + B * st["ys"]) + A * A * st["mm"] + 2 * A * B * st["ms"] + B * B * st["ss"]


def mse(A, B, st, mask=None):
    r = rss_cells(A, B, st)
    g = np.ones(100, bool) if mask is None else mask
    return r[g].sum() / st["n"][g].sum()


def lin_fit(FA, FB, st, ridge=0.0):
    """Least squares for amplitudes th: A = FA @ th, B = FB @ th (FA, FB: 100 x p)."""
    FB = np.where(diag[:, None], 0.0, FB)
    G = (np.einsum("ci,cj,c->ij", FA, FA, st["mm"]) + np.einsum("ci,cj,c->ij", FA, FB, st["ms"])
         + np.einsum("ci,cj,c->ij", FB, FA, st["ms"]) + np.einsum("ci,cj,c->ij", FB, FB, st["ss"]))
    r = FA.T @ st["ym"] + FB.T @ st["ys"]
    return np.linalg.lstsq(G + ridge * np.eye(len(r)), r, rcond=None)[0]


def blocks(colsA, colsB):
    """Design with separate parameters for A (columns colsA, 100 x pA) and B (colsB, 100 x pB)."""
    colsA = np.reshape(colsA, (100, -1)) if np.size(colsA) else np.zeros((100, 0))
    colsB = np.reshape(colsB, (100, -1)) if np.size(colsB) else np.zeros((100, 0))
    zA, zB = np.zeros_like(colsB), np.zeros_like(colsA)
    return np.hstack([colsA, zA]), np.hstack([zB, colsB])


def free_cells(st):
    """Separate A, B in every cell (B absent on the diagonal)."""
    A, B = np.zeros(100), np.zeros(100)
    for c in range(100):
        if st["n"][c] < 50 or aMp[c] == 0:
            continue
        if diag[c]:
            A[c] = st["ym"][c] / st["mm"][c]
        else:
            G = np.array([[st["mm"][c], st["ms"][c]], [st["ms"][c], st["ss"][c]]])
            A[c], B[c] = np.linalg.solve(G, [st["ym"][c], st["ys"][c]])
    return A, B


class Model:
    """A formula: design(shape) -> (FA, FB), linear in the amplitudes; shape parameters fitted by minimisation."""

    def __init__(self, name, design, shape0=(), bounds=None):
        self.name, self.design, self.shape0, self.bounds = name, design, np.array(shape0, float), bounds

    def fit(self, st):
        def prof(s):
            FA, FB = self.design(s)
            th = lin_fit(FA, FB, st)
            return mse(FA @ th, FB @ th, st)
        s = self.shape0
        if len(s):
            best = minimize(prof, s, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-9, maxiter=4000))
            s = best.x
        FA, FB = self.design(s)
        self.shape, self.th = s, lin_fit(FA, FB, st)
        self.A, self.B = FA @ self.th, np.where(diag, 0.0, FB @ self.th)
        self.npar = len(self.th) + len(s)
        return self

    def left(self, st, mask=None):
        """Variance left: mean squared error as a share of Var(y) (validation set: V + lack of fit)."""
        return mse(self.A, self.B, st, mask) / VAR_Y

    def predict(self, q):
        c = cells(q)
        return self.A[c] * P(q["Mp"]) + self.B[c] * P(q["S"])


D_EIG = np.where(m >= 2, 0.9735 ** (m - 2.0), 1.0)          # runner eigenvalue from m = 2 on (not fitted)
N_ = (~diag).astype(float)                                   # x_t is not a new maximum
J_ = (aMp == 1) * 1.0                                        # M_{t-1} one step old
Y_ = ((aS < aMp) & (aS <= 1)) * 1.0                          # runner-up arrived after the maximum, at most one step ago
B1_ = ((aMp == 1) & (aS > 1)) * 1.0                          # runner-up arrived before a maximum that is one step old
E1_ = (e == 1) * 1.0


def formula(name, terms, shape0=(), decay=D_EIG):
    """terms: list of (where, fn), fn(shape) -> cell function (100,).  where: 'S' = S+ (Mp+ on the diagonal),
    'So' = S+ off the diagonal, 'Mo' = Mp+ off the diagonal, 'Md' = Mp+ on the diagonal, 'M' = Mp+ everywhere."""
    def design(s):
        FA, FB = np.zeros((100, len(terms))), np.zeros((100, len(terms)))
        for j, (where, fn) in enumerate(terms):
            f = fn(s) * decay
            if where == "S":
                FA[:, j], FB[:, j] = f * diag, f * ~diag
            elif where == "So":
                FB[:, j] = f * ~diag
            elif where == "Mo":
                FA[:, j] = f * ~diag
            elif where == "Md":
                FA[:, j] = f * diag
            else:
                FA[:, j] = f
        return FA, FB
    return Model(name, design, shape0)


def by_conf(A, B, st):
    """Variance left in each configuration, as a share of Var(y) weighted by the configuration's share."""
    r = rss_cells(A, B, st)
    return {k: r[g].sum() / st["n"].sum() / VAR_Y for k, g in CONF.items()}


def line(model, st_val, ref=None):
    s = f"{model.name:62s} {model.npar:3d} par  left {model.left(st_val):.4%}"
    if ref is not None:
        s += f"  (+{model.left(st_val) - ref:.4%} over free cells)"
    return s
