"""Helpers: per-cell statistics of the main case, Gram matrices of columns c*f(cell)*v, RSS and scores."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS))
from fs_common import f_eval  # noqa: E402

CELLS = np.array([c for c in range(100) if c // 10 >= 2 and c % 10 >= 2 and c // 10 != c % 10])
AM, AS = (CELLS // 10).astype(float), (CELLS % 10).astype(float)
VP = {("M", 1): 0, ("M", -1): 1, ("S", 1): 2, ("S", -1): 3}
VNAME = ["M_t+", "M_t-", "S_t+", "S_t-"]


def load(name):
    d = np.load(HERE / name)
    s = {k: d[k][CELLS] for k in ("G", "b", "yy", "sy", "n")}
    N = s["n"].sum()
    s["N"], s["var"], s["YY"] = N, s["yy"].sum() / N - (s["sy"].sum() / N) ** 2, s["yy"].sum()
    return s


FIT, TEST = load("cells_fit_s41.npz"), load("cells_test_s42.npz")


def gram(F, V, s):
    """F (56, D) functions of the cells, V (D,) value part of each column -> G (D, D), b (D,)."""
    F, V = np.asarray(F, float), np.asarray(V)
    D = F.shape[1]
    G = np.zeros((D, D))
    for p in range(4):
        ip = np.flatnonzero(V == p)
        if not len(ip):
            continue
        for q in range(4):
            iq = np.flatnonzero(V == q)
            if len(iq):
                G[np.ix_(ip, iq)] = F[:, ip].T @ (s["G"][:, p, q][:, None] * F[:, iq])
    b = np.einsum("cj,cj->j", F, s["b"][:, V])
    return G, b


def score(F, V, beta, s):
    G, b = gram(F, V, s)
    return (s["YY"] - 2 * beta @ b + beta @ G @ beta) / (s["N"] * s["var"])


def fit(F, V, s=FIT):
    G, b = gram(F, V, s)
    beta = np.linalg.lstsq(G, b, rcond=1e-13)[0]
    return beta, (s["YY"] - b @ beta) / (s["N"] * s["var"])


def fit_test(F, V):
    """Fit on FIT, score on FIT and TEST (in % of the case's variance)."""
    beta, f = fit(F, V)
    return 100 * f, 100 * score(F, V, beta, TEST), beta


SPEC = json.loads((FS / "spec.json").read_text())["6"]


def spec_columns(groups=None):
    """Columns of the lead's candidate groups on the 56 cells: F (56, D), V (D,), gid (D,)."""
    q = {"aM": AM, "aS": AS, "t": AM}
    cache, F, V, gid = {}, [], [], []
    for i in (range(len(SPEC)) if groups is None else groups):
        g = SPEC[i]
        for c in g["cols"]:
            F.append(f_eval(q, c, cache))
            V.append(VP[(g["value"], g["sign"])])
            gid.append(i)
    return np.column_stack(F), np.array(V), np.array(gid)
