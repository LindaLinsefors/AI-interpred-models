"""Step 1: which terms matter, without a prior shape.

Floors of the form (cell-by-cell fits), then greedy forward selection (orthogonal least squares) over a large
dictionary: value factor (Mp+, S+, Mp, S, 1) x mask (configuration, m = 0, 1, >= 2) x shape (1; cos, sin of k omega e,
of omega aMp, omega aS, omega (aS - aMp) for 7 frequencies; rho^m, rho^e, rho^aMp, rho^aS for 6 decay rates;
rho^m cos, sin(omega e); powers of e, m and the ages; indicators of single values of e, m, aMp, aS).
Fit on the training statistics (seeds 300..315), score on the validation statistics (seeds 400..407).
Variance left = mean squared error / 16.475, as in ../fdata.py (the best possible is 3.49% on the bench).

Run:  python -B select_all.py > select_all.txt     (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import MASKS, MASKS17, columns, dictionary, fit, forward, label, left, load, n_consts     # noqa: E402

Wt, Wv = load("train"), load("val")
print(f"train {int(Wt['N']):,} states, val {int(Wv['N']):,} states; whitened dimension {len(Wt['w'])}")

# ---- floors and simple references
cells = [(np.arange(90) == a).astype(float) for a in range(90)]
refs = {"values only: Mp+, S+": [("Mp+", np.ones(90)), ("S+", np.ones(90))],
        "values only: Mp+, S+ off the diagonal, Mp+ on it": [("Mp+", MASKS["off"] * 1.0), ("S+", MASKS["off"] * 1.0), ("Mp+", MASKS["diag"] * 1.0)],
        "per cell: Mp+, S+": [(v, g) for g in cells for v in ("Mp+", "S+")],
        "per cell: Mp+, S+, 1": [(v, g) for g in cells for v in ("Mp+", "S+", "1")],
        "per cell: Mp+, S+, Mp, S, 1 (floor of the form)": [(v, g) for g in cells for v in ("Mp+", "S+", "Mp", "S", "1")]}
print("\nreferences (variance left on train / val)")
for name, terms in refs.items():
    Zt, Zv = columns(Wt, terms), columns(Wv, terms)
    c = fit(Wt, Zt)
    rank = np.linalg.matrix_rank(Zt)
    print(f"  {name:52s} {rank:4d} parameters   train {left(Wt, Zt, c):.4%}   val {left(Wv, Zv, c):.4%}")

# ---- greedy forward selection over the large dictionary
OMEGAS = (32, 36, 40, 42.75, 46, 50, 56)
RHOS = (0.6, 0.8, 0.9, 0.95, 0.9735, 0.99)
terms = dictionary(OMEGAS, RHOS, masks=MASKS17)
print(f"\ndictionary: {len(terms):,} terms;  omegas {OMEGAS};  rhos {RHOS}")
print("greedy path (number of amplitudes, variance left on train and val, term added):")
path = forward(Wt, Wv, terms, 60)
print("\nwith the fitted nonlinear constants (frequencies, decay rates other than 42.75 deg and 0.9735) counted:")
for sel, c, lt, lv in path[:40]:
    print(f"  {len(sel):3d} amplitudes + {n_consts(terms, sel)} constants = {len(sel) + n_consts(terms, sel):3d} parameters: val {lv:.4%}")
best = path[29]
print("\nthe first 30 terms with their coefficients:")
for j, a in zip(best[0], best[1]):
    print(f"  {a:+9.4f}  {label(terms[j])}")
