"""Step 7: the four formulas of ../cand_sparse.py, refitted on the training statistics, with their constants.

The term sets are those that select_final.py found (beam search of width 150 plus swap search, readable vocabulary):
sizes 3, 5 and 16 at omega = 42.75 deg (the main clock; not fitted), size 8 at a fitted omega.  For the size-8 set
omega is refitted continuously (scan in steps of 0.05 deg on train).  For every set the script also gives the
best omega by the same scan, to show how the preferred frequency moves with the size of the formula.

Run:  python -B fit_formulas.py > fit_formulas.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import A, MASKS, columns, fit, left, load, shapes     # noqa: E402

MASKS["young"] = A["m"] <= 1
Wt, Wv = load("train"), load("val")
W = "{om}"                      # placeholder for the frequency in a shape name
SETS = {
    "sparse_3": [("Mp+", "Mp2", "1"), ("Mp+", "all", f"sin(1*{W}*e)"), ("S+", "all", "0.9735^aMp")],
    "sparse_5": [("Mp+", "all", "1"), ("Mp+", "Mp1", "0.9735^m"), ("S+", "all", f"0.9735^m*sin({W}*e)"),
                 ("S+", "m2", "0.9735^m"), ("S+", "young", "0.9735^aMp")],
    "sparse_9": [("1", "all", "1"), ("Mp+", "all", "1"), ("Mp+", "Mp2", "0.9735^m"), ("Mp+", "all", f"sin(3*{W}*e)"),
                 ("S+", "all", f"0.9735^m*sin({W}*e)"), ("S+", "before1", "1"), ("S+", "m2", "0.9735^m"), ("S+", "young", "1")],
    "sparse_16": [("1", "all", "1"), ("Mp+", "Mp1", "1"), ("Mp+", "all", "0.9735^m"), ("Mp+", "after", f"0.9735^m*cos({W}*e)"),
                  ("Mp+", "beforeD", f"0.9735^m*sin({W}*e)"), ("Mp+", "young", f"sin(3*{W}*e)"),
                  ("S+", "Mp1", f"0.9735^m*sin({W}*e)"), ("S+", "Mp2", f"sin(1*{W}*e)"), ("S+", "all", f"cos(2*{W}*e)"),
                  ("S+", "before", "1"), ("S+", "before1", "1"), ("S+", "before1", f"sin(2*{W}*e)"), ("S+", "m0", "1"),
                  ("S+", "m2", "0.9735^m"), ("S+", "young", "0.9735^aMp"), ("S+", "young", f"0.9735^m*cos({W}*e)")]}


def terms_at(spec, om):
    sh = shapes((om,), (0.9735,), harmonics=(1, 2, 3), extra=False)
    return [(v, sh[s.replace(W, str(om))][0] * MASKS[mk]) for v, mk, s in spec]


def score(spec, om):
    T = terms_at(spec, om)
    Zt, Zv = columns(Wt, T), columns(Wv, T)
    c = fit(Wt, Zt)
    return left(Wt, Zt, c), left(Wv, Zv, c), c


OMEGA = {"sparse_3": 42.75, "sparse_5": 42.75, "sparse_9": 38.3, "sparse_16": 42.75}     # 38.3: the scan below

if __name__ == "__main__":
    grid = np.round(np.arange(30, 50.001, 0.05), 2)
    for name, spec in SETS.items():
        scan = np.array([score(spec, om)[:2] for om in grid])
        i = int(np.argmin(scan[:, 0]))
        lt, lv, c = score(spec, 42.75)
        print(f"\n{name}: {len(spec)} amplitudes")
        print(f"  at omega = 42.75 deg: train {lt:.4%}, val {lv:.4%}")
        print(f"  best omega on train {grid[i]:.2f} deg: train {scan[i, 0]:.4%}, val {scan[i, 1]:.4%}")
        om = grid[i] if name == "sparse_9" else 42.75
        lt, lv, c = score(spec, om)
        print(f"  constants used in cand_sparse.py (omega = {om} deg; {len(spec) + (om != 42.75)} parameters): train {lt:.4%}, val {lv:.4%}")
        for (v, mk, s), a in zip(spec, c):
            print(f"    {a:+.4f}  {v} * {mk} * {s.replace(W, str(om))}")
