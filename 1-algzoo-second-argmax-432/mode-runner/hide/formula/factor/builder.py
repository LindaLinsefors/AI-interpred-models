"""A configurable family of 'base + clock correction' models for the cell coefficients (A of Mp+, B of S+).

    clock(e)  = cos(om (e - e0_k))                     k = d (diagonal), a (after), b (before), or shared
    diagonal:   y = [c + kap_d clock] Mp+
    after:      y = A Mp+ + B S+,  B = [b_a + jump_a [m >= 2] + kap_a clock + one_a [e = 1]] rho^(m-2)_+ (+ young factors)
    before:     likewise with _b
    A = a (1 - dA [aMp = 1]) rhoA^(aMp-2)_+ - lam * (clock part of B)

The spec says which parts exist and which are shared (key -> group name; equal names share one parameter).
"""
import numpy as np

from models import AFTER, AMPc, BEFORE, DEG, DIAG, E, M_, Model, W2

DEFAULT = dict(om=42.75, rho=1.0, rhoA=1.0)


def make(name, spec, fixed=None, init=None):
    """spec: dict part -> parameter name (None = absent).  Parts:
    a, dA, rhoA, lam, c, kap_d, e0_d, b_a, b_b, jump_a, jump_b, kap_a, kap_b, e0_a, e0_b, one_a, one_b, rho, om,
    yb_a (multiplicative factor on B for after m <= 1), y1_a (extra for after m = 1 over m = 0), rho_b (own decay for before)."""
    user_fixed = dict(fixed or {})
    fixed = dict(DEFAULT, **user_fixed)
    names = []
    for part, pname in spec.items():
        if pname is not None and pname not in names and pname not in user_fixed:
            names.append(pname)
    guess = dict(a=1.9, dA=0.5, rhoA=0.98, lam=0.1, c=5.5, kap=1.5, e0=3.0, b=5.0, jump=1.0, one=0.5, rho=0.98, om=42.75,
                 yb=0.2, y1=0.1)
    x0 = []
    for n in names:
        if init and n in init:
            x0.append(init[n]); continue
        base = n.split("_")[0]
        x0.append(guess.get(base, 0.5))

    def val(p, part, default=0.0):
        """Absent part -> DEFAULT (no effect); present -> fitted value, or the user's fixed value."""
        pname = spec.get(part)
        if pname is None:
            return DEFAULT.get(part, default)
        return p[pname] if pname in p else user_fixed.get(pname, default)

    def fn(p):
        om = val(p, "om", 42.75) * DEG
        ck = lambda k: np.cos(om * (E - val(p, "e0_" + k, 3.0)))
        # diagonal
        tot_d = val(p, "c") + val(p, "kap_d") * ck("d")
        # off-diagonal B
        Bk = {}
        clockpart = {}
        for k, mask in (("a", AFTER), ("b", BEFORE)):
            cp = val(p, "kap_" + k) * ck(k)
            Bk[k] = val(p, "b_" + k) + val(p, "jump_" + k) * (M_ >= 2) + cp + val(p, "one_" + k) * (E == 1)
            dec = val(p, "rho_" + k, None) if spec.get("rho_" + k) else val(p, "rho", 1.0)
            Bk[k] = Bk[k] * dec ** np.maximum(M_ - 2, 0)
            clockpart[k] = cp * dec ** np.maximum(M_ - 2, 0)
        Bk["a"] = Bk["a"] * (1 - val(p, "yb_a") * (M_ <= 1)) * (1 + val(p, "y1_a") * (M_ == 1))
        B = np.where(AFTER, Bk["a"], Bk["b"])
        cpart = np.where(AFTER, clockpart["a"], clockpart["b"])
        A = val(p, "a") * (1 - val(p, "dA") * (AMPc == 1)) * val(p, "rhoA", 1.0) ** np.maximum(AMPc - 2, 0) - val(p, "lam") * cpart
        return W2(np.where(DIAG, tot_d, A), np.where(DIAG, 0.0, B))

    return Model(name, names, x0, fn)
