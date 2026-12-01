"""Mechanism-shaped formulas for y = zeta_runner / w_4 from Mp = M_{t-1}, S = S_t and their ages aMp, aS.

Configuration, e and m (all determined by the two ages):
    diagonal  aS = aMp   x_t is a new maximum and S_t = M_{t-1}          e = aMp            m = 0
    after     aS < aMp   the runner-up arrived after the maximum         e = aMp - aS       m = aS
    before    aS > aMp   the runner-up is the old maximum, overtaken     e = aS - aMp       m = aMp
e is the age of the maximum at the event that made the current pair (the arrival of the runner-up, or the
overtaking), m the number of steps since that event.

    g(e) = cos(42.75 deg (e - 1) - psi)  =  cos(42.75 deg (e - 2.84))   for psi = 78.55 deg
    off the diagonal:
        y = lam^(m-2)+ [ (a - k G g [after]) Mp+ + (b + G g + d [e = 1]) S+ ]  -  d [aMp = 1] Mp+  -  dB [after, aS <= 1] S+
    on the diagonal:
        y = (ad + G g) Mp+
with x+ = max(x, 0), (m-2)+ = max(m - 2, 0), [.] = 1 if true else 0, and dB = d unless the formula has its own dB;
in mech9 the configuration 'before' has its own b and psi.

Numbers taken from the weights, not fitted: lam = 0.9735 (eigenvalue of the runner mode), 42.75 deg (angle of the
clock mode), psi = 180 - arg(kappa_C) + 6.75 = 78.55 deg (phase of the comparators' write of the clock; kappa_C =
sum over the comparators of l_runner[n] r_clock[n] = 2.340 at 108.2 deg; 6.75 deg = 42.75 - 36, the clock's shorter
first step).  Fitted numbers (fit: 4,000,000 natural states of seed 3; mech/fit_final.py) are the constants below.
"""
import numpy as np

LAM = 0.9735
OMEGA = 42.75
PSI = 180 - 108.2 + 6.75

P5 = dict(a=1.9301, b=5.0389, ad=5.6457, G=1.5908, d=1.167)
P6 = dict(a=2.0095, b=4.9385, ad=5.5836, G=1.7808, d=1.1723, k=0.14919)
P9 = dict(a=2.0147, b=5.121, ad=5.5689, G=1.826, d=1.102, k=0.1903, bb=4.7699, pb=72.98, dB=1.3268)


def tables(aMp, aS, p):
    """Coefficients A, B of y = A Mp+ + B S+ for ages aMp, aS (arrays), parameters p."""
    diag, after, before = aS == aMp, aS < aMp, aS > aMp
    e = np.where(diag, aMp, np.abs(aS - aMp)).astype(float)
    m = np.where(diag, 0, np.minimum(aS, aMp)).astype(float)
    dec = LAM ** np.maximum(m - 2, 0)
    psi = np.where(before, p.get("pb", PSI), PSI)
    g = np.cos(np.radians(OMEGA * (e - 1) - psi))
    b = np.where(before, p.get("bb", p["b"]), p["b"])
    A_off = (p["a"] - p.get("k", 0.0) * p["G"] * g * after) * dec - p["d"] * (aMp == 1)
    B_off = (b + p["G"] * g + p["d"] * (e == 1)) * dec - p.get("dB", p["d"]) * (after & (aS <= 1))
    return np.where(diag, p["ad"] + p["G"] * g, A_off), np.where(diag, 0.0, B_off)


def predict(q, p):
    A, B = tables(np.asarray(q["aMp"]), np.asarray(q["aS"]), p)
    return A * np.maximum(q["Mp"], 0) + B * np.maximum(q["S"], 0)


FORMULAS = {
    "mech5: values + clock-phase write + neuron-5 pulse step": (5, lambda q: predict(q, P5)),
    "mech6: mech5 + Mp part of a new runner-up's write (k)": (6, lambda q: predict(q, P6)),
    "mech9: mech6 + own base and phase for 'before', own runner-up step": (9, lambda q: predict(q, P9)),
}
