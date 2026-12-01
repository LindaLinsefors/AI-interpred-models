"""Bench numbers for the age-term variants of h06 (skeleton y = D [Mp+ (a N - a1 J) + S+ (b - b1 Y + c g)], fitted on the
fit set), the diagonal alone as one harmonic, and the S+ age term of each cand_harm formula as amplitude R and phase
e0 per configuration:  s sin(w e) + c cos(w e) = R cos(w (e - e0))."""
import sys
from pathlib import Path

import numpy as np

from hlib import FIT_SEEDS, PHI, VAR_Y, J_, Y_, D_EIG, aMp, aS, bench, diag, dsg, e, formula, lack, stats

fit, b = stats(FIT_SEEDS), bench()
W = np.radians(42.75)
d1 = (aS - aMp).astype(float)
phi = np.nan_to_num(PHI[np.minimum(e, 9)])
V = b["v_ages"].mean()
one = lambda s: np.ones(100)
VARIANTS = {
    "no age term": (lambda s: np.zeros(100), ()),
    "cos(42.75 (aS - aMp)), literal": (lambda s: np.cos(W * d1), ()),
    "cos(42.75 (aS - aM)), aM = age of M_t": (lambda s: np.cos(W * e), ()),
    "cos(42.75 (aS - aM) - delta), signed": (lambda s: np.cos(W * dsg - np.radians(s[0])), (60.0,)),
    "cos(42.75 e - delta), e = |aS - aM|": (lambda s: np.cos(W * e - np.radians(s[0])), (60.0,)),
    "sin(42.75 e)": (lambda s: np.sin(W * e), ()),
    "cos(phi(e) - delta)": (lambda s: np.cos(phi - np.radians(s[0])), (60.0,)),
    "cos(omega e - delta), omega fitted": (lambda s: np.cos(np.radians(s[1]) * e - np.radians(s[0])), (60.0, 42.75)),
}
print("age-term variants in the skeleton, bench")
for name, (g, s0) in VARIANTS.items():
    terms = [("Mo", one), ("Mo", lambda s: J_), ("S", one), ("So", lambda s: Y_)] + ([("S", g)] if name != "no age term" else [])
    mod = formula(name, terms, s0).fit(fit)
    L = lack(mod.predict(b), b).mean()
    sh = ", ".join(f"{v:.1f}" for v in mod.shape)
    print(f"  {name:40s} {mod.npar:2d} par  variance left {(V + L) / VAR_Y:.4%}" + (f"   (delta, omega) = ({sh}) deg" if sh else ""))

dg = formula("diag", [("Md", one), ("Md", lambda s: np.cos(W * e)), ("Md", lambda s: np.sin(W * e))], decay=np.ones(100)).fit(fit)
c0, cc, ss = dg.th
print(f"\ndiagonal alone (x_t new maximum): y = Mp+ ({c0:.3f} + {np.hypot(cc, ss):.3f} cos(42.75 deg (aMp - {np.degrees(np.arctan2(ss, cc)) / 42.75:.2f})))")

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cand_harm import FORMULAS   # noqa: E402
print("\nS+ age term as R cos(42.75 deg (e - e0)), by configuration; read off from cand_harm with S+ = 1, Mp+ = 0")
for name, (k, f) in FORMULAS.items():
    out = []
    for lab, (am, a_s) in {"new max": (5, 5), "after, m=0": (6, 0), "after, m>=2": (9, 2), "before, m=1": (1, 5), "before, m>=2": (2, 6)}.items():
        # B as a function of e at fixed m: fit R cos + const over e = 2..7 from the formula itself (exact: B is linear in cos, sin)
        es = np.arange(2, 8)
        if lab == "new max":
            q = dict(Mp=np.zeros(6), S=np.ones(6), aMp=es, aS=es)
        elif lab.startswith("after"):
            mm = 0 if "m=0" in lab else 2
            q = dict(Mp=np.zeros(6), S=np.ones(6), aMp=es + mm, aS=np.full(6, mm))
        else:
            mm = 1 if "m=1" in lab else 2
            q = dict(Mp=np.zeros(6), S=np.ones(6), aMp=np.full(6, mm), aS=es + mm)
        Bv = f(q)                                               # m <= 2 in every probe, so D = 1
        X = np.column_stack([np.ones(6), np.cos(W * es), np.sin(W * es)])
        c0_, cc_, ss_ = np.linalg.lstsq(X, Bv, rcond=None)[0]
        out.append(f"{lab}: {c0_:.2f} + {np.hypot(cc_, ss_):.2f} cos(w(e - {np.degrees(np.arctan2(ss_, cc_)) % 360 / 42.75:.2f}))")
    print(f"  {name}:  " + ";  ".join(out))
