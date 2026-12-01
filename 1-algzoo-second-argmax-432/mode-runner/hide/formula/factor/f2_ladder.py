"""Step 2: a ladder of 'base formula x age correction' models on the per-cell statistics.

Base (values only): y = alpha Mp+ + beta S+ (S < Mp), gamma Mp+ (S = Mp).
Correction: a clock factor g(e) = 1 + kappa cos(omega (e - e0)) on the S+ term (and on the diagonal's only term),
e = |aS - aMp| off the diagonal, aMp on it.  Then the young cases and decays.
Fit on seed 3 (2M states), validation on seed 4 (2M), bench (seed 2) as reference.
Run:  python -B f2_ladder.py > f2_ladder.txt
"""
import time

import numpy as np

from common_f import bench, load
from cstats import free_cells, left, stats
from models import AFTER, AMPc, BEFORE, DEG, DIAG, E, M_, Model, W2, run

t0 = time.time()
d3, d4 = load()
b = bench()
S3, S4, SB = stats(d3), stats(d4), stats(b, target="m_ages")
Wf = free_cells(S3)
print(f"free cells (fit on seed 3): fit {left(Wf, S3):.4%}  val {left(Wf, S4):.4%}  bench {left(Wf, SB):.4%}   ({time.time() - t0:.0f} s)")
W4 = free_cells(S4)
print(f"free cells fitted on the validation set itself (floor of this family): val {left(W4, S4):.4%}")

OM = 42.75
g = lambda p, om=None: 1 + p["kap"] * np.cos((om if om is not None else p.get("om", OM)) * DEG * (E - p["e0"]))
nd = ~DIAG
y1, ya = (AMPc == 1), AFTER & (M_ <= 1)
models = [
    Model("V2: a Mp+ + b S+", ["a", "b"], [1.6, 5.7], lambda p: W2(p["a"], p["b"])),
    Model("V3: + own diag coefficient", ["a", "b", "c"], [1.6, 5.7, 6.2], lambda p: W2(np.where(DIAG, p["c"], p["a"]), np.where(DIAG, 0, p["b"]))),
    Model("F5: V3, S term and diag x g(e), om 42.75", ["a", "b", "c", "kap", "e0"], [1.6, 5.7, 6.2, 0.2, 3],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"]), np.where(DIAG, 0, p["b"] * g(p)))),
    Model("F6: F5 with omega free", ["a", "b", "c", "kap", "e0", "om"], [1.6, 5.7, 6.2, 0.2, 3, 42.75],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"]), np.where(DIAG, 0, p["b"] * g(p)))),
    Model("F5s: shared diag: (a + b g) Mp+ on diag", ["a", "b", "kap", "e0"], [1.6, 5.7, 0.2, 3],
          lambda p: W2(p["a"], p["b"] * g(p))),
    Model("F7: F5 + A x (1 - dA [aMp=1]) + B x (1 - dB [after, m<=1])", ["a", "b", "c", "kap", "e0", "dA", "dB"], [1.6, 5.7, 6.2, 0.2, 3, 0.5, 0.2],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"] * (1 - p["dA"] * y1)), np.where(DIAG, 0, p["b"] * g(p) * (1 - p["dB"] * ya)))),
    Model("F8: F7 + B x rho^(m-2) for m >= 2", ["a", "b", "c", "kap", "e0", "dA", "dB", "rho"], [1.6, 5.7, 6.2, 0.2, 3, 0.5, 0.2, 0.98],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"] * (1 - p["dA"] * y1)),
                       np.where(DIAG, 0, p["b"] * g(p) * (1 - p["dB"] * ya) * p["rho"] ** np.maximum(M_ - 2, 0)))),
    Model("F9: F8 + A x rhoA^(aMp-2) for aMp >= 2", ["a", "b", "c", "kap", "e0", "dA", "dB", "rho", "rhoA"], [1.6, 5.7, 6.2, 0.2, 3, 0.5, 0.2, 0.98, 0.97],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"] * (1 - p["dA"] * y1) * p["rhoA"] ** np.maximum(AMPc - 2, 0)),
                       np.where(DIAG, 0, p["b"] * g(p) * (1 - p["dB"] * ya) * p["rho"] ** np.maximum(M_ - 2, 0)))),
]
print("\nladder (variance left as a share of Var(y))")
res = {}
for mdl in models:
    res[mdl.name] = run(mdl, S3, S4, SB)

# separate clock factors per configuration
def gk(p, k):
    return 1 + p["kap" + k] * np.cos(p.get("om", OM) * DEG * (E - p["e0" + k]))

sep = Model("F12: F9 with own kappa, e0 for diag / after / before",
            ["a", "b", "c", "kapd", "e0d", "kapa", "e0a", "kapb", "e0b", "dA", "dB", "rho", "rhoA"],
            [1.6, 5.7, 6.2, 0.2, 3, 0.2, 3, 0.2, 3, 0.5, 0.2, 0.98, 0.97],
            lambda p: W2(np.where(DIAG, p["c"] * gk(p, "d"), p["a"] * (1 - p["dA"] * y1) * p["rhoA"] ** np.maximum(AMPc - 2, 0)),
                         np.where(DIAG, 0, p["b"] * np.where(AFTER, gk(p, "a"), gk(p, "b")) * (1 - p["dB"] * ya) * p["rho"] ** np.maximum(M_ - 2, 0))))
run(sep, S3, S4, SB)
sep2 = Model("F13: F12 with own b for before", ["a", "b", "bb", "c", "kapd", "e0d", "kapa", "e0a", "kapb", "e0b", "dA", "dB", "rho", "rhoA"],
             [1.6, 5.7, 5.7, 6.2, 0.2, 3, 0.2, 3, 0.2, 3, 0.5, 0.2, 0.98, 0.97],
             lambda p: W2(np.where(DIAG, p["c"] * gk(p, "d"), p["a"] * (1 - p["dA"] * y1) * p["rhoA"] ** np.maximum(AMPc - 2, 0)),
                          np.where(DIAG, 0, np.where(AFTER, p["b"] * gk(p, "a"), p["bb"] * gk(p, "b")) * (1 - p["dB"] * ya) * p["rho"] ** np.maximum(M_ - 2, 0))))
run(sep2, S3, S4, SB)
print(f"\ntotal {time.time() - t0:.0f} s")
