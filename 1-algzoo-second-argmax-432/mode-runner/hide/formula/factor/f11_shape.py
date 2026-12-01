"""Step 11: the shape of the clock term on top of the 10-parameter model (k=10 of f8_subsets).
Variants: a second harmonic; a damped cosine (clock decay 0.951 = |main clock eigenvalue|, no parameter); own
e = 1 values for after and before; m-dependence of the clock amplitude.  Run:  python -B f11_shape.py > f11_shape.txt
"""
import numpy as np

from common_f import bench, load
from cstats import stats
from models import AFTER, AMPc, BEFORE, DEG, DIAG, E, M_, Model, W2, run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")
OM, RHO = 42.75 * DEG, 0.9735
one = (E == 1) & ~DIAG


def model(name, extra_names=(), extra_x0=(), clock=None, onesplit=False, x0=None):
    """k=10 model: A = a (1 - dA [aMp=1]) rho^(aMp-2)+; diag (c + kap h(e)); after (b + jump[m>=2] + kapR h(e) + one[e=1]) rho^(m-2)+;
    before (b_b + kap h(e) + one[e=1]) rho^(m-2)+;  h(e) = cos(om (e - e0)) unless clock is given."""
    names = ["a", "dA", "c", "kap", "kapR", "e0", "b", "b_b", "jump", "one"] + (["oneB"] if onesplit else []) + list(extra_names)
    start = [1.95, 0.57, 5.55, 1.85, 1.13, 2.77, 4.1, 4.9, 1.4, 1.0] + ([1.0] if onesplit else []) + list(extra_x0)

    def fn(p):
        h = np.cos(OM * (E - p["e0"])) if clock is None else clock(p)
        dec = RHO ** np.maximum(M_ - 2, 0)
        A = p["a"] * (1 - p["dA"] * (AMPc == 1)) * RHO ** np.maximum(AMPc - 2, 0)
        Ba = (p["b"] + p["jump"] * (M_ >= 2) + p["kapR"] * h + p["one"] * one) * dec
        Bb = (p["b_b"] + p["kap"] * h + p.get("oneB", p["one"]) * one) * dec
        return W2(np.where(DIAG, p["c"] + p["kap"] * h, A), np.where(DIAG, 0, np.where(AFTER, Ba, Bb)))
    return Model(name, names, start if x0 is None else x0, fn)


run(model("k10"), S3, S4, SB)
run(model("k11: own one for before", onesplit=True), S3, S4, SB)
run(model("k12: + 2nd harmonic (same phase origin)", ["k2"], [0.2],
          clock=lambda p: np.cos(OM * (E - p["e0"])) + p["k2"] * np.cos(2 * OM * (E - p["e0"]))), S3, S4, SB)
run(model("k12: + 2nd harmonic with own phase", ["k2", "e2"], [0.2, 2.8],
          clock=lambda p: np.cos(OM * (E - p["e0"])) + p["k2"] * np.cos(2 * OM * (E - p["e2"]))), S3, S4, SB)
run(model("k10: damped cosine 0.951^e (no parameter)",
          clock=lambda p: 0.951 ** (E - 2.77) * np.cos(OM * (E - p["e0"]))), S3, S4, SB)
run(model("k11: damped cosine lam_c^e (fitted)", ["lc"], [0.95],
          clock=lambda p: p["lc"] ** (E - 2.77) * np.cos(OM * (E - p["e0"]))), S3, S4, SB)
run(model("k11: clipped cosine max(cos, -q)", ["q"], [0.8],
          clock=lambda p: np.maximum(np.cos(OM * (E - p["e0"])), -p["q"])), S3, S4, SB)
run(model("k11: cosine to a power sign(c)|c|^v", ["v"], [1.0],
          clock=lambda p: np.sign(np.cos(OM * (E - p["e0"]))) * np.abs(np.cos(OM * (E - p["e0"]))) ** p["v"]), S3, S4, SB)
