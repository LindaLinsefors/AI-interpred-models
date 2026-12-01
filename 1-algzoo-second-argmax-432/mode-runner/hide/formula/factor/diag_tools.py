"""Diagnostics: where a model's excess error sits, as tables by (configuration, e, m)."""
import numpy as np

from common_f import VAR
from cstats import CV, free_cells


def excess(W, st):
    """Excess SSE per cell over the free per-cell fit, as a share of Var(y) (sums to left(W) - left(free))."""
    Wf = free_cells(st)
    D = W - Wf
    return np.einsum("cp,cpq,cq->c", D, st["G"], D) / st["N"] / VAR


def table(vals, conf, fmt="{:6.2f}", rows=range(1, 10), cols=range(0, 9)):
    """vals (100,) per cell -> printed table, rows e, columns m, for conf in after / before; diag: one row."""
    e, m = CV["e"], CV["m"]
    out = []
    if conf == "diag":
        out.append("  diag e=1..9: " + " ".join(fmt.format(vals[10 * k + k]) for k in range(1, 10)))
        return "\n".join(out)
    mask = CV[conf] & (CV["aMp"] >= 1)
    for r in rows:
        line = []
        for c in cols:
            k = np.where(mask & (e == r) & (m == c))[0]
            line.append(fmt.format(vals[k[0]]) if len(k) else " " * len(fmt.format(0.0)))
        out.append(f"  e={r}: " + " ".join(line))
    return "\n".join(out)


def show_excess(W, st, label):
    ex = excess(W, st) * 1e4
    print(f"\n{label}: excess over free cells, units of 0.01% of Var(y); total {ex.sum():.1f}"
          f" (diag {ex[CV['diag']].sum():.1f}, after {ex[CV['after']].sum():.1f}, before {ex[CV['before']].sum():.1f})")
    print(table(ex, "diag", "{:5.1f}"))
    for conf in ("after", "before"):
        print(f" {conf} (rows e, columns m = 0..8)")
        print(table(ex, conf, "{:5.1f}"))


def show_coefs(W, label, Wf=None):
    print(f"\n{label}: coefficients A (Mp+) and B (S+) by (e, m)" + ("; free fit in brackets" if Wf is not None else ""))
    print(" diag A+B:")
    print(table(W[:, 0] + W[:, 1], "diag"))
    if Wf is not None:
        print(table(Wf[:, 0] + Wf[:, 1], "diag"))
    for conf in ("after", "before"):
        for j, nm in ((0, "A"), (1, "B")):
            print(f" {conf} {nm}:")
            print(table(W[:, j], conf))
            if Wf is not None:
                print(" free:")
                print(table(Wf[:, j], conf))
