"""Step 13: (1) a strict 'base + correction': base coefficients frozen at the values-only fit, only the clock term fitted;
(2) one shared 'young' deficit delta for the input that arrived last (A - delta when aMp = 1; B - delta when the
runner-up arrived after the maximum and aS <= 1), in place of dA and jump.
Run:  python -B f13_young.py > f13_young.txt
"""
import numpy as np

from common_f import bench, load
from cstats import stats
from models import AFTER, AMPc, ASc, BEFORE, DEG, DIAG, E, M_, Model, W2, run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")
OM, RHO = 42.75 * DEG, 0.9735
h = lambda p: np.cos(OM * (E - p["e0"]))
one = ((E == 1) & ~DIAG).astype(float)

print("=== (1) strict base + correction: base 1.631 Mp+ + 5.673 S+ (S < Mp), 6.162 Mp+ (S = Mp) frozen ===")
run(Model("frozen base + kap S+ cos(om (e - e0))", ["kap", "e0"], [1.5, 2.5],
          lambda p: W2(np.where(DIAG, 6.162 + p["kap"] * h(p), 1.631), np.where(DIAG, 0, 5.673 + p["kap"] * h(p)))), S3, S4, SB)
run(Model("frozen base x (1 + kap cos) on the S term", ["kap", "e0"], [0.3, 2.5],
          lambda p: W2(np.where(DIAG, 6.162 * (1 + p["kap"] * h(p)), 1.631), np.where(DIAG, 0, 5.673 * (1 + p["kap"] * h(p))))), S3, S4, SB)
run(Model("frozen base x (1 + kap cos) on the whole", ["kap", "e0"], [0.3, 2.5],
          lambda p: W2(np.where(DIAG, 6.162, 1.631) * (1 + p["kap"] * h(p)), np.where(DIAG, 0, 5.673 * (1 + p["kap"] * h(p))))), S3, S4, SB)

print("\n=== (2) one shared deficit delta for the input that arrived last (age <= 1) ===")
young_A = (AMPc == 1).astype(float)
young_B = (AFTER & (ASc <= 1)).astype(float)


def mk(name, extra=(), dec=True):
    names = ["a", "b", "c", "kap", "e0", "delta"] + list(extra)
    x0 = [1.9, 5.0, 5.6, 1.5, 2.8, 1.2] + [{"b_b": 5.0, "one": 1.0, "kapR": 1.2}[k] for k in extra]

    def fn(p):
        d = RHO ** np.maximum(M_ - 2, 0) if dec else 1.0
        dA = RHO ** np.maximum(AMPc - 2, 0) if dec else 1.0
        A = (p["a"] - p["delta"] * young_A) * dA
        kb = p["kap"]
        ka = p.get("kapR", p["kap"])
        Ba = (p["b"] - p["delta"] * young_B + ka * h(p) + p.get("one", 0) * one) * d
        Bb = (p.get("b_b", p["b"]) + kb * h(p) + p.get("one", 0) * one) * d
        return W2(np.where(DIAG, p["c"] + kb * h(p), A), np.where(DIAG, 0, np.where(AFTER, Ba, Bb)))
    return Model(name + ("" if dec else ", no decay"), names, x0, fn)


for extra in ((), ("b_b",), ("one",), ("b_b", "one"), ("b_b", "one", "kapR")):
    for dec in (True, False):
        run(mk("delta" + "".join(" + " + e for e in extra), extra, dec), S3, S4, SB)
