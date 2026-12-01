"""Exploration 5 for formula_all.md: case 0 (x_t below S_(t-1)), where the six quantities are the same as M_t, S_t
with their ages.  Refits of the structure of formula_M_(t-1)_S_t.md, eq. 3.  Fit seed 1, score on the test set.
Run:  python -B explore5_all.py > explore5_all.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_all import scores     # noqa: E402
from explore_all import P, W, b, d, st_formula     # noqa: E402


def design(q, kind):
    aM, aS = q["aMp"], q["aSp"]
    e = np.abs(aS - aM).astype(float)
    dec = 0.9735 ** np.maximum(np.minimum(aS, aM) - 2, 0)
    g = np.cos(W * (e - 2.84))
    M, S = P(q["Mp"]), P(q["Sp"])
    after = (aS < aM) * 1.0
    cols = {"dec M": dec * M, "dec S": dec * S, "dec S g": dec * S * g, "dec S [e=1]": dec * S * (e == 1),
            "young": -((aM == 1) * M + (aS == 1) * S)}
    if "split" in kind:                       # own level and cosine after / before the maximum
        cols.update({"dec S after": dec * S * after, "dec S g after": dec * S * g * after})
    if "young split" in kind:
        cols["young S"] = -1.0 * (aS == 1) * S
    if "M g" in kind:
        cols.update({"dec M g": dec * M * g, "dec M g after": dec * M * g * after})
    if "sin" in kind:
        cols["dec S sin"] = dec * S * np.sin(W * (e - 2.84))
    return cols


def run(kind):
    m, mb = d["case"] == 0, b["case"] == 0
    cols = design({k: v[m] for k, v in d.items()}, kind)
    coef = np.linalg.lstsq(np.column_stack(list(cols.values())), d["y"][m], rcond=None)[0]
    f = st_formula(b).copy()
    f[mb] = np.column_stack(list(design({k: v[mb] for k, v in b.items() if np.ndim(v)}, kind).values())) @ np.round(coef, 2)
    v, r, cf = scores(f, b)
    print(f"\n{kind:28s} {len(coef):2d} par: left {v:.2%};  case 0: {list(cf.values())[0] + list(cf.values())[1]:.2%}")
    print("   " + ", ".join(f"{n} {x:.2f}" for n, x in zip(cols, coef)))


for kind in ("refit", "split", "split + young split", "split + young split + M g", "split + young split + M g + sin"):
    run(kind)
