"""Exploration 3 for formula_all.md: cases 1, 2 (event at step t) with terms in the age of the old runner-up
S_(t-1).  e = aMp (age of M_(t-1)), eR = |aSp - aMp| (the S_t report's e for the pair M_(t-1), S_(t-1) at step t-1).
Fit seed 1, score on the test set.   Run:  python -B explore3_all.py > explore3_all.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_all import scores     # noqa: E402
from explore_all import P, W, b, d, st_formula, vals     # noqa: E402


def design(q, c, kind):
    e = q["aMp"].astype(float)
    eR = np.abs(q["aSp"] - q["aMp"]).astype(float)
    cs, sn, one = np.cos(W * e), np.sin(W * e), (e == 1).astype(float)
    cols = []
    for v in vals(q, c):
        cols += [v, v * cs, v * sn, v * one]
    R = P(q["Sp"])
    if "eR" in kind:
        cols += [R * np.cos(W * eR), R * np.sin(W * eR), R * (eR == 1)]
    if "young R" in kind:
        cols += [R * (q["aSp"] == 1), R * (q["aSp"] == 2)]
    if "product" in kind:
        for f1 in (np.cos, np.sin):
            for f2 in (np.cos, np.sin):
                cols.append(R * f1(W * e) * f2(W * eR))
    if "R before M" in kind:
        bef = (q["aSp"] > q["aMp"]).astype(float)
        cols += [R * bef, R * bef * cs, R * bef * sn]
    return np.column_stack(cols)


def run(kind):
    f = st_formula(b).copy()
    n = 0
    for c in (1, 2):
        m = d["case"] == c
        X = design({k: v[m] for k, v in d.items()}, c, kind)
        coef = np.linalg.lstsq(X, d["y"][m], rcond=None)[0]
        n += len(coef)
        mb = b["case"] == c
        f[mb] = design({k: v[mb] for k, v in b.items() if np.ndim(v)}, c, kind) @ coef
    v, r, cf = scores(f, b)
    print(f"{kind:40s} {n:3d} par: left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in cf.values()))


for kind in ("harmonic", "harmonic + eR", "harmonic + young R", "harmonic + eR + young R", "harmonic + product",
             "harmonic + R before M", "harmonic + eR + young R + product + R before M"):
    run(kind)
