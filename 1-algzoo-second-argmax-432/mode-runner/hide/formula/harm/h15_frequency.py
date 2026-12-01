"""The frequency in the nested formulas H5, H7, H11, H14: omega fitted (one more parameter) against 42.75 deg (the clock's
eigenvalue angle) and against the clock phase law phi(e); and a scan of omega with the amplitudes refitted."""
import numpy as np

from hlib import D_EIG, E1_, FIT_SEEDS, GROUPS, J_, PHI, VAL_SEEDS, Y_, aMp, diag, e, formula, m, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
nd = ~diag & (aMp > 0)
after = GROUPS["after m=0"] | GROUPS["after m=1"] | GROUPS["after m>=2"]
before = GROUPS["before m=1"] | GROUPS["before m>=2"]
young, m2 = nd & (m <= 1), nd & (m >= 2)
one = lambda s: np.ones(100)
c = lambda mask=None, k=1: (lambda s, a: np.cos(k * a) * (1 if mask is None else mask))
sn = lambda mask=None, k=1: (lambda s, a: np.sin(k * a) * (1 if mask is None else mask))
const = lambda arr: (lambda s, a: arr * 1.0)
H5 = [("Mo", const(1)), ("Mo", const(J_)), ("S", const(1)), ("So", const(Y_)), ("S", sn())]
H7 = H5 + [("S", c()), ("Mo", const(E1_))]
H11 = H7 + [("So", const(before)), ("So", c(m2)), ("So", sn(after)), ("So", const(E1_ * young))]
H14 = H11 + [("So", sn(Y_, 2)), ("Mo", c(after)), ("So", const(E1_))]
FAM = {"H5": H5, "H7": H7, "H11": H11, "H14": H14}


def build(terms, law):
    if law == "fit":
        ang = lambda s: np.radians(s[0]) * e
        s0 = (42.75,)
    else:
        ang = (lambda s: np.radians(42.75) * e) if law == "42.75" else (lambda s: np.nan_to_num(PHI[np.minimum(e, 9)]))
        s0 = ()
    return [(w, (lambda s, f=f: f(s, ang(s)))) for w, f in terms], s0


print(f"{'formula':8s} {'42.75 e':>10s} {'phi(e)':>10s} {'omega fitted':>14s}")
for name, terms in FAM.items():
    out = []
    for law in ("42.75", "phi", "fit"):
        t, s0 = build(terms, law)
        mod = formula(name, t, s0).fit(fit)
        out.append((mod.left(val), mod.shape))
    print(f"{name:8s} {out[0][0]:10.4%} {out[1][0]:10.4%} {out[2][0]:9.4%} at omega = {out[2][1][0]:.2f} deg")
print("\nscan of omega (validation left)")
for om in (30, 34, 38, 40, 41, 42, 42.75, 44, 46, 50):
    row = []
    for name, terms in FAM.items():
        t = [(w, (lambda s, f=f, om=om: f(s, np.radians(om) * e))) for w, f in terms]
        row.append(formula(name, t).fit(fit).left(val))
    print(f"  omega {om:5.2f}: " + "  ".join(f"{n} {v:.4%}" for n, v in zip(FAM, row)))
