"""Per-cell sufficient statistics, so that any formula of the form  y = sum_k W_k(aMp, aS) phi_k(Mp, S)  can be scored
in microseconds: within a cell (aMp, aS) the squared error is a quadratic form in the cell's coefficients W_c.

stats(q, feat, target) -> dict(G (100, p, p), b (100, p), yy (100,), n): sums over the states of each cell,
cell index c = 10 aMp + aS.  For the bench the target is m_ages (group means), and the bench's variance left is
(mean v_ages + mean lack) / Var(y), mean lack = [sum_c (yy - 2 W.b + W'GW)]/n - mean(v_ages)/K.

As residuals for scipy.optimize.least_squares: with G_c = U diag(lam) U', the cell's squared error is
|sqrt(lam) U'W - U'b / sqrt(lam)|^2 + yy - b'G^+ b.
"""
import numpy as np

from common_f import P, VAR

AMP = np.repeat(np.arange(10), 10)          # cell c = 10 aMp + aS
AS = np.tile(np.arange(10), 10)
VALID = (AMP >= 1)                          # aMp >= 1 always; aS in 0..9


def cell_vars():
    """Derived variables for the 100 cells."""
    diag, after, before = AS == AMP, AS < AMP, AS > AMP
    e = np.where(diag, AMP, np.abs(AS - AMP))
    m = np.where(diag, 0, np.minimum(AS, AMP))
    return dict(aMp=AMP, aS=AS, d=AS - AMP, e=e, m=m, diag=diag, after=after, before=before)


CV = cell_vars()


def feat_basic(q):
    return np.column_stack([P(q["Mp"]), P(q["S"])])


def stats(q, feat=feat_basic, target="y"):
    X = feat(q)
    y = q[target]
    c = 10 * q["aMp"].astype(int) + q["aS"].astype(int)
    p = X.shape[1]
    G = np.zeros((100, p, p)); b = np.zeros((100, p)); yy = np.zeros(100); n = np.zeros(100)
    order = np.argsort(c, kind="stable")
    cs, Xs, ys = c[order], X[order], y[order]
    bounds = np.searchsorted(cs, np.arange(101))
    for k in range(100):
        lo, hi = bounds[k], bounds[k + 1]
        if hi > lo:
            Xk, yk = Xs[lo:hi], ys[lo:hi]
            G[k] = Xk.T @ Xk; b[k] = Xk.T @ yk; yy[k] = yk @ yk; n[k] = hi - lo
    out = dict(G=G, b=b, yy=yy, n=n, N=len(y))
    if target == "m_ages":
        out["v_mean"], out["K"] = q["v_ages"].mean(), float(q["K"])
    # square-root factors for least squares
    lam, U = np.linalg.eigh(G)
    keep = lam > 1e-9 * np.maximum(lam.max(-1, keepdims=True), 1e-300)
    sl = np.where(keep, np.sqrt(np.where(keep, lam, 1.0)), 0.0)
    Ub = np.einsum("cpk,cp->ck", U, b)
    out["R"] = sl[:, :, None] * np.transpose(U, (0, 2, 1))           # (100, p, p): rows sqrt(lam_k) U_k'
    out["r0"] = np.where(keep, Ub / np.where(keep, np.sqrt(np.where(keep, lam, 1.0)), 1.0), 0.0)
    out["floor"] = yy - np.sum(out["r0"] ** 2, 1)                     # yy - b'G^+ b
    return out


def sse(W, st):
    """Sum of squared errors of cell coefficients W (100, p)."""
    return np.sum(st["yy"] - 2 * np.einsum("cp,cp->c", W, st["b"]) + np.einsum("cp,cpq,cq->c", W, st["G"], W))


def resid(W, st):
    """Residual vector whose squared norm is sse(W) - sum(floor)."""
    return (np.einsum("cpk,ck->cp", st["R"], W) - st["r0"]).ravel()


def left(W, st):
    """Share of Var(y) left: natural states -> MSE / Var; bench -> (mean v + mean lack) / Var."""
    s = sse(W, st) / st["N"]
    if "v_mean" in st:
        return (st["v_mean"] + s - st["v_mean"] / st["K"]) / VAR
    return s / VAR


def left_by(W, st, mask):
    """Same, restricted to the cells in mask (share of the total Var, i.e. the contribution of these cells)."""
    s = np.sum((st["yy"] - 2 * np.einsum("cp,cp->c", W, st["b"]) + np.einsum("cp,cpq,cq->c", W, st["G"], W))[mask]) / st["N"]
    return s / VAR


def free_cells(st, ridge=1e-9):
    """Best coefficients per cell (free fit)."""
    p = st["b"].shape[1]
    W = np.zeros((100, p))
    for c in range(100):
        if st["n"][c] > 0:
            W[c] = np.linalg.lstsq(st["G"][c] + ridge * np.eye(p), st["b"][c], rcond=None)[0]
    return W
