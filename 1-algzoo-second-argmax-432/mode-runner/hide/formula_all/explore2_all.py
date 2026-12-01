"""Exploration 2 for formula_all.md: at an event at step t (new runner-up or new maximum), the coordinate as a mixture
of the new runner-up N (x_t, or the overtaken maximum M_(t-1)) and the coordinate one step earlier, estimated by
the formula of formula_M_(t-1)_S_t.md at step t-1 (zp).  Fit seed 1, score on the test set (seed 2).
Run:  python -B explore2_all.py > explore2_all.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_all import bench, data, scores     # noqa: E402
from explore_all import P, W, b, cells, d, st_formula     # noqa: E402


def zprev(q):
    """The S_t formula at step t-1: maximum Mp, runner-up Sp, ages aMp - 1, aSp - 1 (age 0 = arrived at t-1)."""
    aM, aS = q["aMp"] - 1, q["aSp"] - 1
    new = aM == 0                                   # Mp was a new maximum at t-1; Sp was the old maximum
    aM_old = np.where(new, aS, aM)                  # in the S_t report's terms: age of M_(t-2) ...
    aS_ = np.where(new, aS, aS)                     # ... and of S_(t-1); on its diagonal both are the overtaken max's age
    return st_formula(dict(aM=aM_old, aS=aS_, Mp=np.where(new, q["Sp"], q["Mp"]), S=q["Sp"], case=np.where(new, 2, 0)))


def design(q, c, kind):
    e = q["aMp"].astype(float)
    N = P(q["S"]) if c == 1 else P(q["Mp"])
    z = zprev(q)
    cs, sn, one = np.cos(W * e), np.sin(W * e), (e == 1).astype(float)
    cols = [z, z * cs, z * sn, N, N * cs, N * sn]
    if kind in ("+ bumps", "+ bumps + Mp", "full"):
        cols += [z * one, N * one]
    if kind in ("+ Mp", "+ bumps + Mp", "full"):
        cols += [P(q["Mp"])] if c == 1 else [P(q["M"])]
    if kind == "full":
        cols += [P(q["Sp"]), P(q["Sp"]) * cs, P(q["Sp"]) * sn]
    return np.column_stack(cols)


def run(kind):
    f = st_formula(b).copy()
    out = []
    for c in (1, 2):
        m = d["case"] == c
        X = design({k: v[m] for k, v in d.items()}, c, kind)
        coef = np.linalg.lstsq(X, d["y"][m], rcond=None)[0]
        mb = b["case"] == c
        f[mb] = design({k: v[mb] for k, v in b.items() if np.ndim(v)}, c, kind) @ coef
        out.append(np.round(coef, 2))
    v, r, cf = scores(f, b)
    print(f"{kind:16s} left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in cf.values()))
    for c, co in zip((1, 2), out):
        print(f"     case {c}: {co}")


for kind in ("basic", "+ bumps", "+ Mp", "+ bumps + Mp", "full"):
    run(kind)

