"""Step 26: shape of the value-independent term on top of clock7 and clock10: gamma max(aMp, aS) plus one more
parameter: a constant, eps cos(42.75 deg phi) (the clock), or own gamma for the diagonal.
Fit seed 3, validation seed 4, bench.  Run:  python -B f26_offset_shape.py > f26_offset_shape.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cand_factor import OM, PARAMS, predict          # noqa: E402
from common_f import bench, load                      # noqa: E402
from cstats import left, resid, stats                 # noqa: E402
from f12_subsets import feat3                         # noqa: E402

d3, d4 = load()
S3, S4, SB = stats(d3, feat3), stats(d4, feat3), stats(bench(), feat3, target="m_ages")
CELL = dict(aMp=np.repeat(np.arange(10), 10), aS=np.tile(np.arange(10), 10))
aMp, aS = CELL["aMp"], CELL["aS"]
diag = aS == aMp
e = np.where(diag, aMp, np.abs(aS - aMp))


def W_of(p, plateau, extra):
    ev = lambda Mp, S: predict(dict(Mp=np.full(100, Mp), S=np.full(100, S), **CELL), p, plateau)
    c0 = ev(0.0, 0.0)
    lin = e - p["e0"]
    phi = np.where(diag, lin, np.maximum(lin, 0.0)) if plateau else lin
    add = {"none": 0.0, "const": p.get("x", 0.0), "eps cos": p.get("x", 0.0) * np.cos(OM * phi),
           "own gamma on the diagonal": p.get("x", 0.0) * diag * aMp}[extra]
    return np.column_stack([ev(1.0, 0.0) - c0, ev(0.0, 1.0) - c0, c0 + add])


for name in ("clock7", "clock10"):
    plateau, p0 = PARAMS[name]
    for extra in ("none", "const", "eps cos", "own gamma on the diagonal"):
        keys = list(p0) + ([] if extra == "none" else ["x"])
        x0 = np.array([p0[k] for k in p0] + ([] if extra == "none" else [0.0]))
        r = least_squares(lambda th: resid(W_of(dict(zip(keys, th)), plateau, extra), S3), x0, x_scale="jac")
        W = W_of(dict(zip(keys, r.x)), plateau, extra)
        xs = f", x = {r.x[-1]:.4f}" if extra != "none" else ""
        print(f"{name} + {extra:26s} k={len(keys):2d}  val {left(W, S4):.4%}  bench {left(W, SB):.4%}{xs}")
