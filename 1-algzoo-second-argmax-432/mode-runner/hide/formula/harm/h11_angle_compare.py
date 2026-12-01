"""The same term structures with three angle laws: 42.75 deg e, the clock phase law phi(e), and
phi_lin(e) = 36 + 43.1 (e - 2) deg for e >= 2, 0 for e = 1 (a two-number description of phi).
Also: omega e with an e = 1 indicator on S, to see whether phi's gain is its e = 1 value."""
import numpy as np

from hlib import E1_, FIT_SEEDS, J_, N_, PHI, VAL_SEEDS, Y_, e, formula, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
one = lambda s: np.ones(100)
ANG = {"42.75 e": np.radians(42.75) * e, "phi(e)": np.nan_to_num(PHI[np.minimum(e, 9)]),
       "phi_lin(e)": np.where(e >= 2, np.radians(36 + 43.1 * (e - 2)), 0.0)}
for name, a in ANG.items():
    c1, s1 = (lambda s, a=a: np.cos(a)), (lambda s, a=a: np.sin(a))
    k7 = [("S", one), ("S", s1), ("S", c1), ("So", lambda s: -Y_), ("Mo", one), ("Mo", lambda s: -J_), ("Mo", lambda s: E1_)]
    k8 = k7 + [("Md", s1)]
    k8c = k7 + [("Md", c1)]
    k9 = k8 + [("Md", c1)]
    k8e = k7 + [("S", lambda s: E1_)]
    k9e = k8 + [("S", lambda s: E1_)]
    for lab, terms in (("k7", k7), ("k8 (+ Md sin)", k8), ("k8 (+ Md cos)", k8c), ("k9 (+ Md cos, sin)", k9),
                       ("k8 (+ S E1)", k8e), ("k9 (+ Md sin, S E1)", k9e)):
        mod = formula(lab, terms).fit(fit)
        print(f"{name:11s} {lab:22s} {mod.npar:3d} par  validation left {mod.left(val):.4%}   {np.round(mod.th, 3)}")
    print()
