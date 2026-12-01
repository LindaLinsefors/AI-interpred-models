"""Step 8: final numbers of ../cand_sparse.py on the bench (seed 2), after a check of the transcription.

Check: on 200,000 fresh states (seed 500) the hand-written formulas of cand_sparse.py must equal the library's
prediction from the same terms with the coefficients refitted on the training statistics (fit_formulas.py), up to
the rounding of the constants to 4 decimals.
Run:  PYTHONIOENCODING=utf-8 python -B evaluate.py > evaluate.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from cand_sparse import FORMULAS                          # noqa: E402
from fdata import CONFIGS, bench, data, lack, report     # noqa: E402
from lib import VAR_Y                                     # noqa: E402  (16.475, as fdata.VAR_Y["normal"])
from fit_formulas import OMEGA, SETS, score, terms_at     # noqa: E402
from lib import cell, value_vector                        # noqa: E402

q = data(200_000, 500)
c_ = cell(q["aMp"], q["aS"])
base = np.column_stack([np.maximum(q["Mp"], 0), np.maximum(q["S"], 0), np.minimum(q["Mp"], 0), np.minimum(q["S"], 0), np.ones(len(q["S"]))])
print("transcription check (largest |cand_sparse - library| on 200,000 states, and the rms of y for scale):")
for name, (npar, f) in FORMULAS.items():
    spec, om = SETS[name], OMEGA[name]
    coef = score(spec, om)[2]
    lib_pred = sum(a * (base @ value_vector(v)[:5]) * g[c_] for (v, g), a in zip(terms_at(spec, om), coef))
    print(f"  {name}: {np.abs(f(q) - lib_pred).max():.5f}   (rms of y {np.sqrt(np.mean(q['y'] ** 2)):.2f})")

b = bench()
rows = []
for name, (npar, f) in FORMULAS.items():
    pred = f(b)
    L = report(pred, b, f"{name}: {npar} parameters")
    rows.append((name, npar, (b["v_ages"].mean() + L) / VAR_Y,
                 [(b["v_ages"][g].mean() + lack(pred, b)[g].mean()) * g.mean() / VAR_Y for g in (c(b) for c in CONFIGS.values())]))
print(f"\nsummary on the bench: variance left (share of Var(y) = {VAR_Y}); best possible {b['v_ages'].mean() / VAR_Y:.2%}")
print(f"  {'formula':10s} {'parameters':>10s} {'all':>8s}   " + "   ".join(f"{k[:22]:>22s}" for k in CONFIGS))
for name, npar, tot, parts in rows:
    print(f"  {name:10s} {npar:10d} {tot:8.2%}   " + "   ".join(f"{x:22.2%}" for x in parts))
