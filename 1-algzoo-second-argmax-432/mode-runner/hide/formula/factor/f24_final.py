"""Step 24: final fits and scores of the four formulas of ../cand_factor.py.
Each form is refitted here on seed 3 (cell statistics, features Mp+, S+, 1) and the printed constants are compared with
those written in cand_factor.py; then the written formulas are scored state by state on seed 4 (natural states) and on
the bench (seed 2) with fdata.report, by configuration.  Reference rows: values only (3 parameters), free cells.
Run:  python -B f24_final.py > f24_final.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cand_factor import FORMULAS, PARAMS, predict      # noqa: E402
from common_f import P, VAR, bench, load, report        # noqa: E402
from cstats import free_cells, left, resid, stats       # noqa: E402
from f12_subsets import feat3                           # noqa: E402

d3, d4 = load()
b = bench()
S3, S4 = stats(d3, feat3), stats(d4, feat3)
CELL = dict(aMp=np.repeat(np.arange(10), 10), aS=np.tile(np.arange(10), 10))


def cell_W(p, plateau):
    """Coefficients of (Mp+, S+, 1) in every cell, read off the formula with unit inputs."""
    ev = lambda Mp, S: predict(dict(Mp=np.full(100, Mp), S=np.full(100, S), **CELL), p, plateau)
    c0 = ev(0.0, 0.0)
    return np.column_stack([ev(1.0, 0.0) - c0, ev(0.0, 1.0) - c0, c0])


print("refit on seed 3 (cell statistics) and comparison with the constants written in cand_factor.py")
for name, (plateau, p) in PARAMS.items():
    keys = list(p)
    r = least_squares(lambda th: resid(cell_W(dict(zip(keys, th)), plateau), S3), np.array([p[k] for k in keys]), x_scale="jac")
    fit = dict(zip(keys, r.x))
    Wfit, Wwritten = cell_W(fit, plateau), cell_W(p, plateau)
    print(f"\n{name} ({len(keys)} parameters, plateau {plateau}):")
    print("   refit:   " + ", ".join(f"{k}={v:.4f}" for k, v in fit.items()))
    print("   written: " + ", ".join(f"{k}={v}" for k, v in p.items()))
    print(f"   validation (seed 4), share of Var(y) left: refit {left(Wfit, S4):.4%}, written {left(Wwritten, S4):.4%}")

print("\n\n==== the written formulas, state by state ====")
q4 = {k: d4[k] for k in ("Mp", "S", "aMp", "aS")}
qb = {k: b[k] for k in ("Mp", "S", "aMp", "aS")}
# reference: values only, fitted on seed 3
eq3, eq4, eqb = (d["aS"] == d["aMp"] for d in (d3, d4, b))
X = lambda d: np.column_stack([P(d["Mp"]), P(d["S"])])
cn = np.linalg.lstsq(X(d3)[~eq3], d3["y"][~eq3], rcond=None)[0]
cd = np.linalg.lstsq(X(d3)[eq3][:, :1], d3["y"][eq3], rcond=None)[0]
base = lambda d, eq: np.where(eq, cd[0] * P(d["Mp"]), X(d) @ cn)
print(f"values only: {cn[0]:.3f} Mp+ + {cn[1]:.3f} S+ (aS != aMp), {cd[0]:.3f} Mp+ (aS = aMp):"
      f" validation {np.mean((d4['y'] - base(d4, eq4)) ** 2) / VAR:.4%}")
report(base(b, eqb), b, "values only (3 parameters)")
Wf = free_cells(stats(d3))
Sb2 = stats(b, target="m_ages")
print(f"\nfree cells A(aMp, aS) Mp+ + B(aMp, aS) S+ (about 170 parameters): validation {left(Wf, stats(d4)):.4%}, bench {left(Wf, Sb2):.4%}")
for name, (k, f) in FORMULAS.items():
    v = np.mean((d4["y"] - f(q4)) ** 2) / VAR
    print(f"\n{name}: {k} parameters; validation (seed 4) MSE / Var(y) = {v:.4%}")
    report(f(qb), b, f"{name} on the bench")
