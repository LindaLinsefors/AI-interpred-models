"""Baselines: values only, and free A, B in every cell; validation set against the bench; shares of the groups."""
import numpy as np

from hlib import (CONF, FIT_SEEDS, GROUPS, VAL_SEEDS, VAR_Y, bench, by_conf, diag, free_cells, lack, lin_fit, mse, stats)

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
b = bench()
cb = b["aMp"] * 10 + b["aS"]
print(f"fit {fit['n'].sum():,.0f} states, validation {val['n'].sum():,.0f}; Var(y) used: {VAR_Y}")
print("shares of the groups:", {k: round(val["n"][g].sum() / val["n"].sum(), 4) for k, g in GROUPS.items()})


def show(name, A, B, npar):
    f = A[cb] * np.maximum(b["Mp"], 0) + np.where(diag, 0, B)[cb] * np.maximum(b["S"], 0)
    L = lack(f, b).mean()
    print(f"{name:20s} {npar:4d} par  validation left {mse(A, B, val) / VAR_Y:.4%}   bench left {(b['v_ages'].mean() + L) / VAR_Y:.4%}"
          f"   (lack {L:.4f})")
    print("      by configuration (validation):", {k: f"{v:.4%}" for k, v in by_conf(A, B, val).items()})


FA = np.column_stack([~diag, diag, np.zeros(100)]).astype(float)     # values only: a Mp+ + b S+ off the diagonal, c Mp+ on it
FB = np.column_stack([np.zeros(100), np.zeros(100), ~diag]).astype(float)
th = lin_fit(FA, FB, fit)
print("values only:", np.round(th, 3))
show("values only", FA @ th, FB @ th, 3)
A, B = free_cells(fit)
show("free cells", A, B, int(((fit["n"] > 0) & (np.arange(100) >= 10)).sum() + ((fit["n"] > 0) & ~diag & (np.arange(100) >= 10)).sum()))
print(f"best possible (bench): {b['v_ages'].mean() / VAR_Y:.4%};  by configuration:",
      {k: f"{b['v_ages'][g[cb]].sum() / len(cb) / VAR_Y:.4%}" for k, g in CONF.items()})
