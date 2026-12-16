"""The state of M_16,10 in the basis of modes and pulse neurons, and the probe data of
linear-probes-positive (same code, same seed, so the same states).

Parts (12): the nine modes of the resting map A = W[P̄, P̄] (mechanistic-report/hide/modes.py:
level, runner, clock, h2, alt, h3, short, trans, echo) and the pulse neurons n4, n5, n9.
Coordinates q = C h (16 numbers): one per real mode (zeta = l . h[P̄]), Re and Im of zeta for a
complex pair, and h[4], h[5], h[9]. The inverse splits h into the parts' components,
h = sum_j CINV[:, j] q[j], where a mode's component is zeta r (2 Re(zeta r) for a pair).
A linear readout w . h is then sum_j (CINV^T w)[j] . q[j]: the piece of part j.
The update probes "probe 1" also read x_t; it is the extra part "x_t" (column 16).
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CASE = HERE.parent.parent                                      # 1-algzoo-second-argmax-432
sys.path[:0] = [str(CASE / "mechanistic-report" / "hide"), str(CASE / "hide" / "linear-probes-positive")]

import modes                                                    # noqa: E402
from linear_probes import T, data, pooled, r2                   # noqa: E402,F401
from update_probes import EVENTS, events, features, stack       # noqa: E402,F401

PARTS = modes.NAMES + ["n4", "n5", "n9"]
PARTS_X = PARTS + ["x_t"]


def _basis():
    rows, part = [], []
    for nm in modes.NAMES:
        left = np.zeros(16, complex)
        left[modes.ORD] = modes.LEFT[nm]
        rows += [left.real, left.imag] if modes.IS_COMPLEX[nm] else [left.real]
        part += [nm] * (2 if modes.IS_COMPLEX[nm] else 1)
    for n in (4, 5, 9):
        rows.append(np.eye(16)[n])
        part.append(f"n{n}")
    return np.array(rows), np.array(part + ["x_t"])


C, PART = _basis()
CINV = np.linalg.inv(C)
IDX = {p: np.flatnonzero(PART == p) for p in PARTS_X}


def to_q(F):
    """Features (n, 16) or (n, 17) = [h, x_t] -> coordinates in the same layout."""
    return np.concatenate([F[:, :16] @ C.T, F[:, 16:]], axis=1)


def to_wq(w):
    """Readout weights on [h(, x_t)] (F,) or (F, K) -> weights on the coordinates."""
    return np.concatenate([CINV.T @ w[:16], w[16:]], axis=0)


def pieces(Q, wq, parts):
    """Piece of each part in the readout: dict part -> (n,) or (n, K)."""
    return {p: Q[:, IDX[p]] @ wq[IDX[p]] for p in parts}


def increment(X):
    """d[t, n] = ReLU(x_t - max(0, x_0..x_(t-1))) (as in increment_probe.py)."""
    record = np.maximum.accumulate(np.c_[np.zeros(len(X)), X[:, :-1]], axis=1)
    return np.maximum(X - record, 0).T


def classifier_sets(kind, i, n_train=200_000, seed=0):
    """Pooled train/test features and labels of one classifier probe, as coordinates.
    kind 'age': i = 3 v + k (v = 0 incl, 1 excl x_t; k = rank 0..2); 'upd1'/'upd2': event i."""
    (Xtr, Xte), (Htr, Hte), (Ytr, Yte) = data(n_train, seed)
    if kind == "age":
        v, k = divmod(i, 3)
        tr, te = pooled(Htr, Ytr[v, 3 + k]), pooled(Hte, Yte[v, 3 + k])
    else:
        p = 1 if kind == "upd1" else 2
        tr = stack(features(Xtr, Htr, p), events(Xtr)[i])
        te = stack(features(Xte, Hte, p), events(Xte)[i])
    return (tr[0], tr[1].astype(int)), (te[0], te[1].astype(int))


def refit(job, n_sub=400_000):
    """Refit one classifier probe (C = 10, standardised features, like the originals) on a
    subset of parts; return the pooled held-out accuracy. job = (kind, i, mode, part) with
    mode 'all', 'alone' (part j only) or 'without' (all but part j)."""
    from sklearn.linear_model import LogisticRegression
    kind, i, mode, part = job
    (Ft, yt), (Fe, ye) = classifier_sets(kind, i)
    Qt, Qe = to_q(Ft), to_q(Fe)
    cols = np.arange(Qt.shape[1])
    keep = {"all": cols, "alone": IDX.get(part), "without": np.setdiff1d(cols, IDX.get(part, []))}[mode]
    sub = np.random.default_rng(1).choice(len(Qt), min(n_sub, len(Qt)), replace=False)
    X = Qt[sub][:, keep]
    mu, sd = X.mean(0), X.std(0) + 1e-12
    clf = LogisticRegression(C=10.0, max_iter=3000).fit((X - mu) / sd, yt[sub])
    return job, float((clf.predict((Qe[:, keep] - mu) / sd) == ye).mean())


if __name__ == "__main__":
    H = np.random.default_rng(0).standard_normal((1000, 16))
    Q = to_q(H)
    w = np.random.default_rng(1).standard_normal(16)
    P = pieces(Q, to_wq(w), PARTS)
    print("max |sum of pieces - w.h| =", np.abs(sum(P.values()) - H @ w).max())
    print("coordinates per part:", {p: len(IDX[p]) for p in PARTS_X})
    z = modes.coords(H)                                         # check against modes.py
    for nm in modes.NAMES:
        comp = (Q[:, IDX[nm]] @ CINV[:, IDX[nm]].T)[:, modes.ORD]
        ref = np.real((2 if modes.IS_COMPLEX[nm] else 1) * np.multiply.outer(z[nm], modes.RIGHT[nm]))
        assert np.abs(comp - ref).max() < 1e-9, nm
    print("mode components equal zeta r (2 Re(zeta r) for pairs)")
