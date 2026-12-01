"""Exploration: how the coefficients of M_{t-1}+ and S_t+ depend on the ages, with several bases in e.

e = age of the maximum at the event that made the current pair: |aS - aMp| off the diagonal, aMp on the diagonal
(x_t is a new maximum and overtakes M_{t-1}, which then has age aMp).  m = min(aS, aMp) = steps since that event.
Per configuration (after: aS < aMp; before: aS > aMp; diag: aS = aMp) and per group of m (0, 1, >= 2):
    y ~ A(e) Mp+ + B(e) S+,  with A, B expanded in a basis of e, times rho^(m-2) for m >= 2 (B only).
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata import bench, data, lack, report     # noqa: E402

P = lambda a: np.maximum(a, 0)
d, b = data(2_000_000, 1), bench()


def basis(e, kind, w):
    one = np.ones(len(e))
    if kind == "const":
        return [one]
    if kind == "onehot":
        return [(e == k).astype(float) for k in range(1, 10)]
    n = int(kind[-1])                                         # "harm1", "harm2", "harm3"
    return [one] + [f(k * w * e) for k in range(1, n + 1) for f in (np.cos, np.sin)]


def design(q, bA="harm1", bB="harm1", young=True, rho=0.98, omega=42.75, young_basis=None):
    w = np.radians(omega)
    diag, after, before = q["aS"] == q["aMp"], q["aS"] < q["aMp"], q["aS"] > q["aMp"]
    e = np.where(diag, q["aMp"], np.abs(q["aS"] - q["aMp"]))
    m = np.minimum(q["aS"], q["aMp"])
    Mp, S = P(q["Mp"]), P(q["S"])
    cols = [Mp * f * diag for f in basis(e, bA if bA != "const" else "harm1", w)]
    for conf, ms in ((after, (0, 1)), (before, (1,))):
        groups = [(conf & (m >= 2), np.where(m >= 2, rho ** (m - 2.0), 0))]
        groups += [(conf & (m == k), 1.0) for k in (ms if young else ())]
        if not young:
            groups[0] = (conf, np.where(m >= 2, rho ** (m - 2.0), 1.0))
        for gi, (g, dec) in enumerate(groups):
            yb = young_basis if (gi > 0 and young_basis) else None
            cols += [Mp * f * g for f in basis(e, yb or bA, w)]
            cols += [S * dec * f * g for f in basis(e, yb or bB, w)]
    return np.column_stack(cols)


def run(label, show=False, **kw):
    X = design(d, **kw)
    coef = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    f = design(b, **kw) @ coef
    if show:
        report(f, b, f"{label}: {X.shape[1]} parameters")
    L = lack(f, b)
    conf = lambda g: L[g].mean()
    print(f"{label:58s} {X.shape[1]:3d} par   lack {L.mean():.4f}   diag {conf(b['aS'] == b['aMp']):.3f}  aS=0 {conf(b['aS'] == 0):.3f}"
          f"  after {conf((b['aS'] > 0) & (b['aS'] < b['aMp'])):.3f}  before {conf(b['aS'] > b['aMp']):.3f}")
    return coef


print("lack of fit against the best function of the four quantities (cell by cell, free A and B: 0.0358)")
run("A const, B harm1, young, rho .98", bA="const", bB="harm1")
run("A harm1, B harm1, young, rho .98", bA="harm1", bB="harm1")
run("A harm1, B harm2, young, rho .98", bA="harm1", bB="harm2")
run("A harm2, B harm2, young, rho .98", bA="harm2", bB="harm2")
run("A harm2, B harm3, young, rho .98", bA="harm2", bB="harm3")
run("A onehot, B onehot, young, rho .98", bA="onehot", bB="onehot")
for rho in (1.0, 0.97, 0.95):
    run(f"A onehot, B onehot, young, rho {rho}", bA="onehot", bB="onehot", rho=rho)
run("A harm1, B harm1, no young terms, rho .98", bA="harm1", bB="harm1", young=False)
run("A harm1, B harm2, young basis harm1", bA="harm1", bB="harm2", young_basis="harm1")
print("\nomega scan, A harm1, B harm2, young, rho .98")
for om in (36, 40, 42.75, 45, 50):
    run(f"  omega {om}", bA="harm1", bB="harm2", omega=om)
run("A harm1, B harm2, young, rho .98", show=True, bA="harm1", bB="harm2")
