"""Exploration 3: the mech structure plus a clock term in aMp (the clock phase at step t, when the unknown x_t
arrives).  Fit seed 1, score on the test set.
Run:  python -B explore3_sp.py > explore3_sp.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_sp import bench, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)
d, b = data(2_000_000, 1), bench()


def design(q, e0=2.7, on_M=True, on_S=True, harm=1, young_cos=False):
    e = np.abs(q["aSp"] - q["aMp"]).astype(float)
    a = q["aMp"].astype(float)
    dec = 0.9735 ** np.maximum(np.minimum(q["aSp"], q["aMp"]) - 2, 0)
    Mp, Sp = P(q["Mp"]), P(q["Sp"])
    young = (q["aMp"] == 1) * Mp + (q["aSp"] == 1) * Sp
    cols = [dec * Mp, dec * Sp, dec * Sp * np.cos(W * (e - e0)), dec * Sp * (e == 1), -young]
    for k in range(1, harm + 1):
        for f in (np.cos, np.sin):
            if on_M:
                cols.append(Mp * f(k * W * a))
            if on_S:
                cols.append(Sp * f(k * W * a))
    if young_cos:
        cols += [young * np.cos(W * a), young * np.sin(W * a)]
    return np.column_stack(cols)


def run(label, **kw):
    X = design(d, **kw)
    c = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    v, r, cf = scores(design(b, **kw) @ c, b)
    print(f"{label:52s} {X.shape[1]:3d} par: left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in cf.values()))
    return c


run("mech, no clock term in aMp", on_M=False, on_S=False)
run("+ cos, sin(w aMp) on Mp+")
c = run("+ cos, sin(w aMp) on Mp+ only", on_S=False)
print("   coefficients", np.round(c, 3))
run("+ cos, sin(w aMp) on Sp+ only", on_M=False)
run("+ harmonics 1, 2 of w aMp on Mp+, Sp+", harm=2)
run("+ cos, sin on Mp+, Sp+ and on the young step", young_cos=True)
for e0 in (2.4, 2.6, 2.8, 3.0):
    run(f"+ cos, sin(w aMp) on Mp+ only, e0 = {e0}", on_S=False, e0=e0)


# ---- the clock term in aMp on the gap Mp+ - Sp+
c = run("(9 par) coefficients:")
print("   coefficients", np.round(c, 3))


def design_gap(q, e0=2.7, a1=None):
    X = design(q, e0=e0, on_M=False, on_S=False)
    a = q["aMp"].astype(float)
    gap = P(q["Mp"]) - P(q["Sp"])
    if a1 is None:
        return np.column_stack([X, gap * np.cos(W * a), gap * np.sin(W * a)])
    return np.column_stack([X, gap * np.cos(W * (a - a1))])


X = design_gap(d)
c = np.linalg.lstsq(X, d["y"], rcond=None)[0]
v, r, cf = scores(design_gap(b) @ c, b)
amp, ph = np.hypot(c[5], c[6]), np.degrees(np.arctan2(c[6], c[5])) / 42.75
print(f"gap term: {amp:.3f} (Mp+ - Sp+) cos(42.75 (aMp - {ph:.2f}))   7 par: left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in cf.values()))
print("   coefficients", np.round(c, 3))
