"""Per group: excess over free cells (points of Var(y), validation) for bases of A(e) and B(e).

Bases in e: const; h1 = 1, cos(w e), sin(w e); h2 = h1 + cos(2 w e), sin(2 w e); onehot.  The angle is w e with
w = 42.75 deg, or w fitted per group, or the clock phase law phi(e) of report_v2 section 5 in place of w e.
For m >= 2, A and B carry rA^(m-2), rB^(m-2) with rA, rB fitted.  Groups are fitted separately (additive excesses).
"""
from itertools import product

import numpy as np

from hlib import FIT_SEEDS, GROUPS, PHI, VAL_SEEDS, VAR_Y, Model, blocks, e, free_cells, m, rss_cells, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
A0, B0 = free_cells(fit)
N = val["n"].sum()
free_rss = rss_cells(A0, B0, val)


def basis(kind, ang, g):
    one = np.where(g, 1.0, 0.0)
    if kind == "0":
        return np.zeros((100, 0))
    if kind == "const":
        return one[:, None]
    if kind == "onehot":
        return np.array([(e == k) & g for k in range(1, 10)], float).T
    K = int(kind[1])
    cols = [one] + [f(k * ang) * one for k in range(1, K + 1) for f in (np.cos, np.sin)]
    return np.array(cols).T


def model(g, kA, kB, angle, m0):
    has_m = len(set(m[g])) > 1
    om0 = [42.75] if angle == "w fitted" else []
    sh0 = om0 + ([0.96, 0.98] if has_m else [])

    def design(s):
        ang = np.radians(s[0]) * e if angle == "w fitted" else (np.radians(42.75) * e if angle == "42.75" else np.nan_to_num(PHI[np.minimum(e, 9)]))
        rA, rB = (s[-2], s[-1]) if has_m else (1.0, 1.0)
        return blocks(basis(kA, ang, g) * (rA ** (m - m0))[:, None], basis(kB, ang, g) * (rB ** (m - m0))[:, None])
    return Model("", design, sh0)


print(f"{'group':12s} {'A basis':7s} {'B basis':7s} {'angle':9s} {'par':>4s} {'excess':>9s}  shape")
for name, g in GROUPS.items():
    m0 = 0 if name == "diag" else int(m[g].min())
    stg = {k: np.where(g, v, 0) for k, v in fit.items()}
    combos = [("const", "const"), ("h1", "const"), ("const", "h1"), ("h1", "h1"), ("h1", "h2"), ("h2", "h2"), ("onehot", "onehot")]
    if name == "diag":
        combos = [("const", "0"), ("h1", "0"), ("h2", "0"), ("onehot", "0")]
    for (kA, kB), angle in product(combos, ("42.75", "w fitted", "phi(e)")):
        if angle != "42.75" and "h" not in kA + kB:
            continue
        mod = model(g, kA, kB, angle, m0).fit(stg)
        ex = (rss_cells(mod.A, mod.B, val)[g].sum() - free_rss[g].sum()) / N / VAR_Y
        print(f"{name:12s} {kA:7s} {kB:7s} {angle:9s} {mod.npar:4d} {ex:+9.4%}  {np.round(mod.shape, 3)}")
