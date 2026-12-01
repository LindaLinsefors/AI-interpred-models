"""Free tables arranged by e (age of the then-maximum at the event) and m (steps since the event), per group;
then, per group, how much a separable form A(e) rA^(m - m0), B(e) rB^(m - m0) (free A(e), B(e)) loses.

Excess = (squared error of the model - that of free cells) on the validation set, in points of Var(y)
(the groups are disjoint, so the excesses of separate fits add up)."""
import numpy as np

from hlib import FIT_SEEDS, GROUPS, VAL_SEEDS, VAR_Y, Model, blocks, diag, e, free_cells, m, rss_cells, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
A0, B0 = free_cells(fit)
N = val["n"].sum()
free_rss = rss_cells(A0, B0, val)
np.set_printoptions(precision=2, suppress=True, linewidth=160)

for name, g in GROUPS.items():
    ms = sorted(set(m[g & (fit["n"] > 50)]))
    print(f"\n{name}: share {val['n'][g].sum() / N:.3f}; rows e = 1..9, columns m = {ms}")
    for lab, T in (("A (coef. of Mp+)", A0), ("B (coef. of S+)", B0)):
        if lab.startswith("B") and name == "diag":
            continue
        tab = np.full((9, len(ms)), np.nan)
        for c in np.where(g & (fit["n"] > 50))[0]:
            tab[e[c] - 1, ms.index(m[c])] = T[c]
        print(f"  {lab}\n{tab}")


def sep_design(g, rA, rB, m0):
    oh = np.array([(e == k) & g for k in range(1, 10)], float).T              # one-hot in e, 100 x 9
    return blocks(oh * (rA ** (m - m0))[:, None], oh * (rB ** (m - m0))[:, None])


print("\nexcess over free cells, points of Var(y) (validation); separable form per group")
for name, g in GROUPS.items():
    m0 = 0 if name == "diag" else int(m[g].min())
    for label, shape0 in (("rA = rB = 1", None), ("rA, rB fitted", (0.98, 0.98))):
        if shape0 is None:
            mod = Model("", lambda s, g=g, m0=m0: sep_design(g, 1.0, 1.0, m0))
        else:
            mod = Model("", lambda s, g=g, m0=m0: sep_design(g, s[0], s[1], m0), shape0)
        mod.fit({k: np.where(g, v, 0) for k, v in fit.items()})
        ex = (rss_cells(mod.A, mod.B, val)[g].sum() - free_rss[g].sum()) / N / VAR_Y
        print(f"  {name:12s} {label:15s} excess {ex:+.4%}   shape {np.round(mod.shape, 4)}")
