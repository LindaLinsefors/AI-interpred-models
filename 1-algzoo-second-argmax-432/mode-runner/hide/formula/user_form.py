"""The user's suggested form, step by step, in one skeleton (lead).  Fitted on 2,000,000 states (seed 1), scored on
the bench (seed 2).  All models: on the diagonal (aS = aMp, S_t = M_(t-1)) y = c(ages) Mp+; off it y = a Mp+ + B(ages) S+.

  (a) values only:                                B = b
  (b) literal cos(42.75 deg (aS - aMp)):          B = b + k cos(w (aS - aMp))
  (c) the same with a phase:                       B = b + k1 cos(w (aS - aMp)) + k2 sin(w (aS - aMp))
  (d) unsigned e (e = aMp on the diagonal), phase: B = b + k1 cos(w e) + k2 sin(w e);  c = c0 + c1 cos(w aMp) + c2 sin(w aMp)
  (e) mech5 (cand_mech.py): (d) with a shared amplitude, the phase from the weights, decay 0.9735^(m-2), and the
      steps for inputs at most one step old and for e = 1

Run:  python -B user_form.py > user_form.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata import VAR_Y, bench, data, lack     # noqa: E402
import cand_mech                               # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)


def design(q, model):
    diag = q["aS"] == q["aMp"]
    off, Mp, S = ~diag, P(q["Mp"]), P(q["S"])
    dlt = (q["aS"] - q["aMp"]).astype(float)
    e = np.where(diag, q["aMp"], np.abs(dlt)).astype(float)
    cols = [Mp * diag, Mp * off, S * off]
    if model == "b":
        cols += [S * off * np.cos(W * dlt)]
    if model == "c":
        cols += [S * off * np.cos(W * dlt), S * off * np.sin(W * dlt)]
    if model == "d":
        cols += [S * off * np.cos(W * e), S * off * np.sin(W * e), Mp * diag * np.cos(W * e), Mp * diag * np.sin(W * e)]
    return np.column_stack(cols)


d, b = data(2_000_000, 1), bench()
pos = b["S"] > 0.2
ratio_var = (b["y"][pos] / b["Mp"][pos]).var()
best = b["v_ages"].mean()
print(f"best possible: {best / VAR_Y['normal']:.2%} left;  y / M_(t-1) on S_t > 0.2: {(b['v_ages'][pos] / b['Mp'][pos] ** 2).mean() / ratio_var:.2%}")
labels = {"a": "values only", "b": "literal cos(42.75 deg (aS - aMp))", "c": "signed difference with a phase",
          "d": "unsigned e (aMp on the diagonal) with a phase"}
for model, label in labels.items():
    X = design(d, model)
    coef = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    f = design(b, model) @ coef
    L = lack(f, b)
    print(f"({model}) {label:48s} {X.shape[1]} parameters: left {(best + L.mean()) / VAR_Y['normal']:.2%}, "
          f"ratio {((b['v_ages'][pos] + L[pos]) / b['Mp'][pos] ** 2).mean() / ratio_var:.2%};  coefficients {np.round(coef, 3)}")
    if model == "d":
        k1, k2 = coef[3], coef[4]
        print(f"     off the diagonal the age term is {np.hypot(k1, k2):.3f} cos(42.75 deg (e - {np.degrees(np.arctan2(k2, k1)) / 42.75:.2f}))")
f = cand_mech.FORMULAS[next(iter(cand_mech.FORMULAS))][1]({k: b[k] for k in ("Mp", "S", "aMp", "aS")})
L = lack(f, b)
print(f"(e) mech5                                              5 parameters: left {(best + L.mean()) / VAR_Y['normal']:.2%}, "
      f"ratio {((b['v_ages'][pos] + L[pos]) / b['Mp'][pos] ** 2).mean() / ratio_var:.2%}")
