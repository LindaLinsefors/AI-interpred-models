"""Check (lead): with the third largest input T_t added, does the cosine in e turn into "the coordinate still holds
the old runner-up"?  Per cell of the two ages, y ~ A Mp+ + B S+ (+ C T+), fitted on seed 12 (2,000,000 states) and
scored on the natural y of other states (seed 13).  T_t is not one of the four quantities; this is a diagnosis.

Run:  python -B check_T.py > check_T.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata import VAR_Y, data     # noqa: E402

P = lambda a: np.maximum(np.nan_to_num(a, neginf=0.0), 0)
tr, te = data(2_000_000, 12), data(1_000_000, 13)
for q in (tr, te):
    q["e"] = np.where(q["aS"] == q["aMp"], q["aMp"], np.abs(q["aS"] - q["aMp"]))
    q["m"] = np.where(q["aS"] == q["aMp"], 0, np.minimum(q["aS"], q["aMp"]))
coef = {}
for with_T in (False, True):
    pred = np.zeros(len(te["y"]))
    for am in range(1, 10):
        for a_s in range(10):
            g, h = (tr["aMp"] == am) & (tr["aS"] == a_s), (te["aMp"] == am) & (te["aS"] == a_s)
            if g.sum() < 50:
                continue
            cols = lambda q, k: [P(q["Mp"][k])] + ([] if am == a_s else [P(q["S"][k])]) + ([P(q["T"][k])] if with_T else [])
            c = np.linalg.lstsq(np.column_stack(cols(tr, g)), tr["y"][g], rcond=None)[0]
            pred[h] = np.column_stack(cols(te, h)) @ c
            coef[with_T, am, a_s] = c
    print(f"per cell, {'Mp+, S+, T+' if with_T else 'Mp+, S+'}: variance left on held-out states {((te['y'] - pred) ** 2).mean() / VAR_Y['normal']:.2%}")

print("\ncoefficients of S+ and T+ (with T+ in the fit) by e, averaged over the cells of each group (rows: groups; columns e = 1..8)")
for name, test in (("after, m >= 2", lambda am, a_s: a_s < am and a_s >= 2), ("before, m >= 2", lambda am, a_s: a_s > am and am >= 2),
                   ("after, m = 0 (x_t new runner-up)", lambda am, a_s: a_s == 0), ("diagonal (x_t new maximum)", lambda am, a_s: a_s == am)):
    for j, label in ((1, "S+"), (2, "T+")):
        if name.startswith("diagonal"):
            j = j - 1 if label == "T+" else None
        row = []
        for e in range(1, 9):
            vals = [c[j] for (wt, am, a_s), c in coef.items()
                    if wt and j is not None and test(am, a_s) and (abs(a_s - am) if a_s != am else am) == e]
            row.append(np.mean(vals) if vals else np.nan)
        print(f"  {name:34s} {('Mp+' if name.startswith('diagonal') and label == 'S+' else label):4s}" + " ".join(f"{v:6.2f}" for v in row))
