"""Checks of the formula mech5 (cand_mech.py), by the lead.

1. The phase from the weights.  When the comparators C = {1, 6, 7, 8} are switched off at an event, the runner
   coordinate receives -sum_n l_runner[n] (W h)_n over n in C.  The clock's part of (W h)_n is 2 Re(lam_clock z r_clock[n]),
   so the clock's part of the write is -2 Re(lam_clock z kappa_C), kappa_C = sum_{n in C} l_runner[n] r_clock[n].
   It is largest when the clock phase at the event is 180 deg - arg(kappa_C).
2. The written formula, implemented here from its equation, against cand_mech.mech5 on the bench states.
3. The free coefficient of S+ by e (m >= 2, and per configuration) against the formula's.

Run:  python -B check_mech5.py > check_mech5.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent.parent / "mechanistic-report" / "hide"))
from modes import LAM, LEFT, RIGHT, ORD      # noqa: E402
from fdata import bench, data                # noqa: E402
import cand_mech                             # noqa: E402

# ---- 1. phase
C = [ORD.index(n) for n in (1, 6, 7, 8)]
kappa = np.real(LEFT["runner"])[C] @ RIGHT["clock"][C]
peak = 180 - np.degrees(np.angle(kappa))
print(f"kappa_C = {abs(kappa):.3f} at {np.degrees(np.angle(kappa)):.1f} deg;  clock eigenvalue {abs(LAM['clock']):.4f} at {np.degrees(np.angle(LAM['clock'])):.2f} deg")
print(f"the clock part of the comparators' write is largest at clock phase {peak:.1f} deg (phase of lam_clock z at the event)")
phi = {1: 0, 2: 36, 3: 79, 4: 123, 5: 166, 6: 209, 7: 251, 8: 294, 9: 338}       # report_v2.md section 5: phase of z at age a_M
ev = {e: phi[e - 1] + 42.75 for e in range(2, 10)}                                  # phase of lam z_(t-1) when the event finds the max at age e
print("phase at the event by e = 2..9:", [round(v, 1) for v in ev.values()])
e_peak = 3 - (ev[3] - peak) / 42.75
print(f"peak at e = {e_peak:.2f}  (the formula uses cos(42.75 deg (e - 2.84)))")

# ---- 2. the formula from its equation
P = lambda a: np.maximum(a, 0)
g = lambda e: np.cos(np.radians(42.75 * (e - 2.84)))


def mech5(Mp, S, aM, aS, a=1.9301, b=5.0389, ad=5.6457, G=1.5908, d=1.167):
    out = np.empty(len(Mp))
    for i in range(len(Mp)):
        if aS[i] == aM[i]:                                                       # x_t is a new maximum: S_t = M_(t-1)
            out[i] = (ad + G * g(aM[i])) * P(Mp[i])
            continue
        e, m = abs(aS[i] - aM[i]), min(aS[i], aM[i])
        y = 0.9735 ** max(m - 2, 0) * (a * P(Mp[i]) + (b + G * g(e) + d * (e == 1)) * P(S[i]))
        y -= d * ((aM[i] == 1) * P(Mp[i]) + (aS[i] < aM[i] and aS[i] <= 1) * P(S[i]))
        out[i] = y
    return out


b_ = bench()
n = 20_000
mine = mech5(b_["Mp"][:n], b_["S"][:n], b_["aMp"][:n], b_["aS"][:n])
theirs = cand_mech.FORMULAS[next(iter(cand_mech.FORMULAS))][1]({k: b_[k][:n] for k in ("Mp", "S", "aMp", "aS")})
print(f"\nformula written out against cand_mech: largest difference {np.abs(mine - theirs).max():.2e} over {n:,} bench states")
psi_exact = 180 - np.degrees(np.angle(kappa)) + 6.75
print(f"(cand_mech uses psi = 78.55 deg; from the unrounded kappa it is {psi_exact:.2f} deg, peak e = {1 + psi_exact / 42.75:.3f})")

# ---- 3. free coefficient of S+ by e against the formula, m >= 2 (both scaled to m = 2)
d = data(2_000_000, 11)
diag, after, before = d["aS"] == d["aMp"], d["aS"] < d["aMp"], d["aS"] > d["aMp"]
e = np.where(diag, d["aMp"], np.abs(d["aS"] - d["aMp"]))
m = np.minimum(d["aS"], d["aMp"])
dec = 0.9735 ** np.maximum(m - 2, 0)
print("\ncoefficient of S+ (diagonal: of Mp+) by e = 1..9, free fit per e (seed 11) against the formula")
for name, grp in (("after, m >= 2", after & (m >= 2)), ("before, m >= 2", before & (m >= 2)), ("diagonal", diag)):
    free, form = [], []
    for k in range(1, 10):
        s = grp & (e == k)
        if s.sum() < 2000:
            free.append(np.nan); form.append(np.nan); continue
        if name == "diagonal":
            c = np.linalg.lstsq(P(d["Mp"][s])[:, None], d["y"][s], rcond=None)[0]
            free.append(c[0]); form.append(5.6457 + 1.5908 * g(k))
        else:
            c = np.linalg.lstsq(np.column_stack([P(d["Mp"][s]) * dec[s], P(d["S"][s]) * dec[s]]), d["y"][s], rcond=None)[0]
            free.append(c[1]); form.append(5.0389 + 1.5908 * g(k) + 1.167 * (k == 1))
    print(f"  {name:15s} free:    " + " ".join(f"{v:5.2f}" for v in free))
    print(f"  {'':15s} formula: " + " ".join(f"{v:5.2f}" for v in form))
