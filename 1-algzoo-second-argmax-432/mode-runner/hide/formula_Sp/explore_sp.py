"""Exploration for the formula with S_(t-1): values only, cell by cell, and the mech5 structure with the ages.

e = |aSp - aMp| (the age of the older input when the newer one arrived), a_new = min(aSp, aMp) (steps since then).
Fitted on seed 1 (2,000,000 states); scored on the test set (seed 2).
Run:  python -B explore_sp.py > explore_sp.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_sp import bench, best, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)
d, b = data(2_000_000, 1), bench()
bv, br, bc = best(b)
print(f"best possible: {bv:.2%} left, scale-free {br:.2%};  values only: {best(b, 'vals')[0]:.2%}")
print("   by configuration (share of the total variance):", {k: f"{v:.2%}" for k, v in bc.items()})


def show(label, f, k):
    v, r, c = scores(f, b)
    print(f"{label:62s} {k:4d} par: left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in c.values()))


def fit(cols_fn, label):
    X = cols_fn(d)
    c = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    show(label, cols_fn(b) @ c, X.shape[1])
    return c


c = fit(lambda q: np.column_stack([P(q["Mp"]), P(q["Sp"])]), "values: a Mp+ + b Sp+")
print("   coefficients", np.round(c, 3))
c = fit(lambda q: np.column_stack([P(q["Mp"]), P(q["Sp"]), np.minimum(q["Mp"], 0), np.minimum(q["Sp"], 0), np.ones(len(q["Mp"]))]),
        "values with negative parts and a constant")

# cell by cell
pred = np.zeros(len(b["y"]))
for am in range(1, 10):
    for a_s in range(1, 10):
        g, h = (d["aMp"] == am) & (d["aSp"] == a_s), (b["aMp"] == am) & (b["aSp"] == a_s)
        if am == a_s or g.sum() < 50:
            continue
        cc = np.linalg.lstsq(np.column_stack([P(d["Mp"][g]), P(d["Sp"][g])]), d["y"][g], rcond=None)[0]
        pred[h] = cc[0] * P(b["Mp"][h]) + cc[1] * P(b["Sp"][h])
show("free coefficients of Mp+, Sp+ per cell of the two ages", pred, 144)


def mech(q, e0, young=True, bump=True, decay=True):
    e = np.abs(q["aSp"] - q["aMp"]).astype(float)
    an = np.minimum(q["aSp"], q["aMp"])
    dec = 0.9735 ** np.maximum(an - 2, 0) if decay else np.ones(len(e))
    g = np.cos(W * (e - e0))
    cols = [dec * P(q["Mp"]), dec * P(q["Sp"]), dec * g * P(q["Sp"])]
    if bump:
        cols.append(dec * (e == 1) * P(q["Sp"]))
    if young:
        cols.append(-((q["aMp"] == 1) * P(q["Mp"]) + (q["aSp"] == 1) * P(q["Sp"])))
    return np.column_stack(cols)


for e0 in (2.0, 2.4, 2.6, 2.8, 2.84, 3.0, 3.2, 3.6):
    c = fit(lambda q: mech(q, e0), f"mech structure (5 numbers), peak e0 = {e0}")
print("   coefficients at the last e0", np.round(c, 3))
for opts in (dict(young=False), dict(bump=False), dict(decay=False)):
    fit(lambda q: mech(q, 2.84, **opts), f"mech structure, peak 2.84, without {list(opts)[0]}")
fit(lambda q: np.column_stack([mech(q, 2.84)[:, :2], mech(q, 2.84)[:, 3:]]), "mech structure, no cosine")
