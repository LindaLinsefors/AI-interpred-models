"""Fit the three formulas of cand_mech.py (its own functional form, cand_mech.tables) on the cell statistics of
seed 3 (4M states), validate on seed 4 (2M); refit on seed 6, validate on seed 7, for the stability of the numbers.
Prints the constants to be written into cand_mech.py, and checks that the file's constants reproduce the fit."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from mlib import AM, AS, VAR_Y, cell_stats, fit, mse    # noqa: E402
import cand_mech as cm                                  # noqa: E402

FORMS = {"mech5": (["a", "b", "ad", "G", "d"], cm.P5),
         "mech6": (["a", "b", "ad", "G", "d", "k"], cm.P6),
         "mech9": (["a", "b", "ad", "G", "d", "k", "bb", "pb", "dB"], cm.P9)}
START = dict(a=1.9, b=5.0, ad=5.6, G=1.6, d=1.15, k=0.15, bb=4.8, pb=75.0, dB=1.3)
valid = AM >= 1


def grid(p):
    A, B = cm.tables(AM, AS, p)
    return np.where(valid, A, 0), np.where(valid, B, 0)


for fs, vs in ((3, 4), (6, 7)):
    sf, sv = cell_stats(4_000_000, fs), cell_stats(2_000_000, vs)
    print(f"\nfit seed {fs}, validation seed {vs}")
    for name, (names, const) in FORMS.items():
        th, _ = fit(lambda th: grid(dict(zip(names, th))), np.array([START[n] for n in names]), sf)
        p = dict(zip(names, th))
        print(f"  {name}: validation {mse(sv, *grid(p)) / VAR_Y:.3%};  constants in the file: {mse(sv, *grid(const)) / VAR_Y:.3%}")
        print("     dict(" + ", ".join(f"{n}={x:.5g}" for n, x in p.items()) + ")")
