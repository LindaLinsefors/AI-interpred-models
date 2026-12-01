"""Which age variable?  The user's form cos(42.75 deg (a - a_M)) and alternatives, in one skeleton.

Skeleton (5 amplitudes + the age term):  y = D [Mp+ (a N - a1 J) + S+ (b - b1 Y + c g)]
  N = [aS != aMp] (x_t is not a new maximum), J = [aMp = 1], Y = [aS < aMp and aS <= 1] (runner-up arrived after the
  maximum, at this step or the last), D = 0.9735^(m-2) for m >= 2, else 1 (m = min(aS, aMp) off the diagonal).
  On the diagonal S+ = Mp+, so the S terms act there too.
Age variables: e = |aS - aM| with aM = age of M_t (aM = 0 on the diagonal, so e = aMp there); d = aS - aM (signed);
d1 = aS - aMp (the literal difference with the age of M_{t-1}: 0 on the diagonal); phi(e) = clock phase law.
Shape parameters (delta, omega) by minimisation on the fit set; validation left printed.
Also: c g on both Mp+ and S+ (separate amplitudes), and g as a factor on the whole formula.
"""
import numpy as np
from scipy.optimize import minimize

from hlib import FIT_SEEDS, PHI, VAL_SEEDS, VAR_Y, Model, aMp, aS, blocks, diag, dsg, e, m, mse, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
W = np.radians(42.75)
D = np.where(m >= 2, 0.9735 ** (m - 2.0), 1.0)
N, J, Y = (~diag).astype(float), (aMp == 1) * 1.0, ((aS < aMp) & (aS <= 1)) * 1.0
d1 = (aS - aMp).astype(float)
phi = np.nan_to_num(PHI[np.minimum(e, 9)])


def skel(g, on_M=False):
    cA = [D * N, -D * J, D * diag * 1.0, D * diag * g] if not on_M else [D * N, -D * J, D * diag * 1.0, D * diag * g, D * N * g]
    cB = [D, -D * Y, D * g]
    # S terms on the diagonal act on Mp+ (S+ = Mp+): columns D*diag (b there) and D*diag*g (c there) share b, c
    FA, FB = blocks(np.column_stack(cA[:2] + cA[4:]), np.column_stack(cB))
    FA[:, len(cA[:2] + cA[4:]):] += np.column_stack([D * diag, np.zeros(100), D * diag * g])   # b, -b1 (0 on diag), c on diag
    return FA, FB


variants = {
    "no age term (c = 0)": (lambda s: np.zeros(100), ()),
    "cos(42.75 d1), d1 = aS - aMp (literal)": (lambda s: np.cos(W * d1), ()),
    "cos(42.75 e) = cos(42.75 (aS - aM))": (lambda s: np.cos(W * e), ()),
    "sin(42.75 e)": (lambda s: np.sin(W * e), ()),
    "cos(42.75 d1 - delta)": (lambda s: np.cos(W * d1 - np.radians(s[0])), (60.0,)),
    "cos(42.75 d - delta), d signed": (lambda s: np.cos(W * dsg - np.radians(s[0])), (60.0,)),
    "cos(42.75 e - delta), e = |d|": (lambda s: np.cos(W * e - np.radians(s[0])), (60.0,)),
    "cos(phi(e) - delta)": (lambda s: np.cos(phi - np.radians(s[0])), (60.0,)),
    "cos(omega e - delta), omega fitted": (lambda s: np.cos(np.radians(s[1]) * e - np.radians(s[0])), (60.0, 42.75)),
}
print(f"{'age term g':42s} {'par':>4s} {'validation left':>16s}   shape (delta, omega in deg)")
for name, (gf, s0) in variants.items():
    mod = Model(name, lambda s, gf=gf: skel(gf(s)), s0).fit(fit)
    print(f"{name:42s} {mod.npar:4d} {mod.left(val):15.4%}   {np.round(mod.shape, 2)}   amplitudes {np.round(mod.th, 3)}")

print("\nthe age term on both values: + c' Mp+ g off the diagonal")
for name in ("cos(42.75 e - delta), e = |d|", "cos(phi(e) - delta)"):
    gf, s0 = variants[name]
    mod = Model(name, lambda s, gf=gf: skel(gf(s), on_M=True), s0).fit(fit)
    print(f"{name:42s} {mod.npar:4d} {mod.left(val):15.4%}   {np.round(mod.shape, 2)}   amplitudes {np.round(mod.th, 3)}")

print("\nas a factor: y = D [Mp+ (a N - a1 J) + S+ (b - b1 Y)] (1 + c g)")
for name in ("cos(42.75 e) = cos(42.75 (aS - aM))", "cos(42.75 e - delta), e = |d|", "cos(phi(e) - delta)"):
    gf, s0 = variants[name]

    def AB(p, gf=gf, ns=len(s0)):
        g = gf(p[:ns]); a, a1, b, b1, c = p[ns:]
        fac = 1 + c * g
        return D * (a * N - a1 * J + b * diag) * fac, D * (b - b1 * Y) * fac
    p0 = np.r_[s0, 1.8, 1.0, 5.7, 1.4, 0.2]
    r = minimize(lambda p: mse(*AB(p), fit), p0, method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-6, fatol=1e-10))
    print(f"{name:42s} {len(p0):4d} {mse(*AB(r.x), val) / VAR_Y:15.4%}   params {np.round(r.x, 3)}")
