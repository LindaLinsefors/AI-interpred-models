"""Step 9: the user's proposal, "values first, then a correction with cos(42.75 deg (a - a_M))", tested directly.

P = Mp+, Q = S+; u = aS - aMp (the user's a - a_M; 0 on the diagonal); e as in lib.py (aMp on the diagonal).
All amplitudes are refitted jointly by least squares on train (seeds 300..315) and scored on val (seeds 400..407).
The multiplicative forms are fitted by nonlinear least squares.  omega: 42.75 deg, and the best on train (scan
30..55 deg in steps of 0.25 deg; it counts as one more parameter).

Run:  python -B user_form.py > user_form.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import A, MASKS, columns, fit, left, load     # noqa: E402

Wt, Wv = load("train"), load("val")
one, off, diag = np.ones(90), MASKS["off"] * 1.0, MASKS["diag"] * 1.0
u, e = (A["aS"] - A["aMp"]).astype(float), A["e"].astype(float)


def additive(om, kind):
    w = np.radians(om)
    c = {"u": np.cos(w * u), "e": np.cos(w * e)}
    s = {"u": np.sin(w * np.abs(u)), "e": np.sin(w * e)}
    return {"P, Q": [("Mp+", one), ("S+", one)],
            "P, Q, cos on Q": [("Mp+", one), ("S+", one), ("S+", c[kind])],
            "P, Q, cos and sin on Q": [("Mp+", one), ("S+", one), ("S+", c[kind]), ("S+", s[kind])],
            "P, Q, cos and sin on P and Q": [("Mp+", one), ("S+", one), ("S+", c[kind]), ("S+", s[kind]), ("Mp+", c[kind]), ("Mp+", s[kind])],
            "P, Q off diag, P on diag, cos and sin on Q": [("Mp+", off), ("S+", off), ("Mp+", diag), ("S+", c[kind]), ("S+", s[kind])]}


def multiplicative(om, kind, phase):
    """(a P + b Q)(1 + c cos + d sin): nonlinear in the parameters."""
    w = np.radians(om)
    c, s = (np.cos(w * u), np.sin(w * np.abs(u))) if kind == "u" else (np.cos(w * e), np.sin(w * e))
    T = [("Mp+", one), ("Mp+", c), ("Mp+", s), ("S+", one), ("S+", c), ("S+", s)]
    Zt, Zv = columns(Wt, T), columns(Wv, T)
    vec = lambda th: np.array([th[0], th[0] * th[2], th[0] * th[3] * phase, th[1], th[1] * th[2], th[1] * th[3] * phase])
    r = least_squares(lambda th: Wt["w"] - Zt @ vec(th), x0=[1.6, 5.7, 0.1, 0.1])
    return left(Wt, Zt, vec(r.x)), left(Wv, Zv, vec(r.x)), r.x


def lin(T):
    Zt, Zv = columns(Wt, T), columns(Wv, T)
    c = fit(Wt, Zt)
    return left(Wt, Zt, c), left(Wv, Zv, c), c


grid = np.arange(30, 55.01, 0.25)
print("additive corrections (amplitudes refitted jointly); variance left on val, at 42.75 deg and at the best omega on train")
for kind, desc in (("u", "phase variable u = aS - aMp (user's form; 0 on the diagonal)"), ("e", "phase variable e (aMp on the diagonal)")):
    print(f"\n  {desc}")
    for name in additive(42.75, kind):
        lt, lv, c = lin(additive(42.75, kind)[name])
        k = len(c)
        if "cos" not in name:
            print(f"    {name:46s} {k} amplitudes: val {lv:.3%}   coefficients {np.round(c, 3)}")
            continue
        scan = [lin(additive(om, kind)[name])[:2] for om in grid]
        i = int(np.argmin([s[0] for s in scan]))
        print(f"    {name:46s} {k} amplitudes: val {lv:.3%} at 42.75 deg (coefficients {np.round(c, 3)});"
              f"  best omega {grid[i]:.2f} deg: val {scan[i][1]:.3%}")

print("\nmultiplicative correction (a P + b Q)(1 + c cos(omega x) + d sin(omega x)); val at 42.75 deg, then at the best omega")
for kind in ("u", "e"):
    for phase in (0, 1):
        lt, lv, th = multiplicative(42.75, kind, phase)
        scan = [multiplicative(om, kind, phase)[:2] for om in grid[::4]]
        i = int(np.argmin([s[0] for s in scan]))
        print(f"  x = {kind}, {'cos and sin' if phase else 'cos only   '}: {3 + phase} parameters: val {lv:.3%} at 42.75 deg"
              f" (a, b, c, d = {np.round(th[:2 + 1 + phase], 3)});  best omega {grid[::4][i]:.1f} deg: val {scan[i][1]:.3%}")
