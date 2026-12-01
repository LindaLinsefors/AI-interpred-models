"""Structured formulas of increasing size (decay 0.9735^(m-2) from m = 2 on in every term, not fitted).

Angle: a(e) = 42.75 deg e, or the clock phase law phi(e), or omega e with omega fitted.  N, J, Y, B1, E1 as in hlib:
N = [aS != aMp], J = [aMp = 1], Y = [aS < aMp, aS <= 1], B1 = [aMp = 1 < aS], E1 = [e = 1].
"""
import numpy as np

from hlib import B1_, E1_, FIT_SEEDS, J_, PHI, VAL_SEEDS, Y_, by_conf, diag, e, formula, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
one = lambda s: np.ones(100)
W = np.radians(42.75)
ANG = {"42.75e": lambda s: W * e, "phi": lambda s: np.nan_to_num(PHI[np.minimum(e, 9)]), "w fit": lambda s: np.radians(s[-1]) * e}


def h(k, f, ang):
    return lambda s: f(k * ANG[ang](s))


def family(ang):
    om = (42.75,) if ang == "w fit" else ()
    c1, s1, c2, s2 = h(1, np.cos, ang), h(1, np.sin, ang), h(2, np.cos, ang), h(2, np.sin, ang)
    base = [("Mo", one), ("Mo", lambda s: -J_), ("S", one), ("So", lambda s: -Y_)]
    F = {}
    F["F1: S (b + c1 cos + s1 sin)"] = base + [("S", c1), ("S", s1)]
    F["F1d: + own diag phase"] = F["F1: S (b + c1 cos + s1 sin)"] + [("Md", c1), ("Md", s1)]
    F["F2: + 2nd harmonic on S"] = F["F1d: + own diag phase"] + [("S", c2), ("S", s2)]
    F["F2e: + E1 on Mp, S"] = F["F2: + 2nd harmonic on S"] + [("Mo", lambda s: E1_), ("S", lambda s: E1_)]
    F["F2b: + B1 on S"] = F["F2e: + E1 on Mp, S"] + [("So", lambda s: B1_)]
    F["F2y: + young harmonics"] = F["F2b: + B1 on S"] + [("So", lambda s: Y_ * c1(s)), ("So", lambda s: Y_ * s1(s))]
    F["F2m: + harmonics on Mp"] = F["F2y: + young harmonics"] + [("Mo", c1), ("Mo", s1)]
    return {k: (v, om) for k, v in F.items()}


for ang in ANG:
    print(f"\nangle {ang}")
    for name, (terms, om) in family(ang).items():
        mod = formula(name, terms, om).fit(fit)
        print(f"  {name:32s} {mod.npar:3d} par  validation left {mod.left(val):.4%}" + (f"   omega {mod.shape[-1]:.2f}" if om else ""))
