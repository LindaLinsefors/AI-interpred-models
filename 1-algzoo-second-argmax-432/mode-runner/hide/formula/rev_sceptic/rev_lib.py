"""Helpers for the sceptic review of mode-runner/formula.md (reviewer's scripts; nothing here is used by the report).

Imports fdata.py (one folder up) for the data, the test sets and the scoring.  Adds the quantities that the formula
of section 1 uses (configuration, e, a_new, decay, young indicators) and a least-squares fit of that formula with any
cosine term put in place of g(e).
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FORM = HERE.parent
sys.path.insert(0, str(FORM))
sys.path.insert(0, str(FORM.parent.parent.parent / "mechanistic-report" / "hide"))
from fdata import VAR_Y, bench, data, lack          # noqa: E402,F401
from eval_candidates import bench2                  # noqa: E402,F401

W = np.radians(42.75)
LAM_R = 0.9735
P = lambda a: np.maximum(a, 0)


def derived(q):
    aM, aS = q["aMp"].astype(int), q["aS"].astype(int)
    diag, after, before = aS == aM, aS < aM, aS > aM
    e = np.where(diag, aM, np.abs(aS - aM)).astype(float)
    m = np.where(diag, 0, np.minimum(aS, aM)).astype(float)
    return dict(aM=aM, aS=aS, diag=diag, off=~diag, after=after, before=before, e=e, m=m,
                d=(aS - aM).astype(float), dec=LAM_R ** np.maximum(m - 2, 0),
                yM=(aM == 1) & ~diag, yS=(aS <= 1) & after, E1=(e == 1) & ~diag,
                Mp=P(q["Mp"]), S=P(q["S"]))


def design(q, g_off=None, g_diag=None, extra=()):
    """Columns of the section-1 formula with the cosine replaced:
         off the diagonal  dec (a Mp + (b + sum_j G_j g_off_j + delta [e=1]) S) - delta ([aM=1] Mp + [aS<=1, after] S)
         on the diagonal   (a_d + sum_j G_j g_diag_j) Mp
       g_off, g_diag: lists of functions of the derived dict (one per shared amplitude G_j); a None entry in g_diag
       means that amplitude does not act on the diagonal.  extra: more columns (functions of the derived dict)."""
    z = derived(q)
    off, diag, dec, Mp, S = z["off"], z["diag"], z["dec"], z["Mp"], z["S"]
    cols = [off * dec * Mp, off * dec * S,
            off * (dec * z["E1"] * S - z["yM"] * Mp - z["yS"] * S),
            diag * Mp]
    names = ["a", "b", "delta", "a_d"]
    for j, go in enumerate(g_off or []):
        gd = (g_diag or [None] * len(g_off))[j]
        col = off * dec * go(z) * S + (diag * gd(z) * Mp if gd is not None else 0)
        cols.append(col); names.append(f"G{j}")
    for k, fn in enumerate(extra):
        cols.append(fn(z)); names.append(f"x{k}")
    return np.column_stack(cols), names


def scores(f, b):
    """Variance left (share of Var y) and the scale-free share, as in fdata/eval_candidates."""
    L = lack(f, b)
    pos = b["S"] > 0.2
    left = (b["v_ages"].mean() + L.mean()) / VAR_Y["normal"]
    ratio = ((b["v_ages"][pos] + L[pos]) / b["Mp"][pos] ** 2).mean() / (b["y"][pos] / b["Mp"][pos]).var()
    return left, ratio


def fit(d, g_off=None, g_diag=None, extra=()):
    X, names = design(d, g_off, g_diag, extra)
    c = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    return c, names


def predict(q, c, g_off=None, g_diag=None, extra=()):
    return design(q, g_off, g_diag, extra)[0] @ c
