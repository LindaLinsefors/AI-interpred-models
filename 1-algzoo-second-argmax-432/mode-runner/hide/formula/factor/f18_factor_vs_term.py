"""Step 18: for the 7-parameter model, the clock as an additive term in the S+ coefficient (b + kap cos) or as a factor
on it ((b - delta [aS <= 1] + eta [e = 1]) (1 + kap' cos)), and the same on the diagonal.
Run:  python -B f18_factor_vs_term.py > f18_factor_vs_term.txt
"""
import numpy as np

from common_f import bench, load
from cstats import stats
from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model, W2, run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")
one = ((E == 1) & ~DIAG).astype(float)
yA, yB = (AMPc == 1).astype(float), (AFTER & (ASc <= 1)).astype(float)
dec = 0.9735 ** np.maximum(M_ - 2, 0)
h = lambda p: np.cos(42.75 * DEG * (E - p["e0"]))
names = ["a", "b", "c", "kap", "e0", "delta", "one"]
run(Model("term:   B = (b - delta[aS<=1] + kap cos + eta[e=1]) rho^(m-2)", names, [1.9, 5.0, 5.6, 1.5, 2.8, 1.1, 1.1],
          lambda p: W2(np.where(DIAG, p["c"] + p["kap"] * h(p), p["a"] - p["delta"] * yA),
                       np.where(DIAG, 0, (p["b"] - p["delta"] * yB + p["kap"] * h(p) + p["one"] * one) * dec))), S3, S4, SB)
run(Model("factor: B = (b - delta[aS<=1] + eta[e=1]) (1 + kap cos) rho^(m-2)", names, [1.9, 5.0, 5.6, 0.3, 2.8, 1.1, 1.1],
          lambda p: W2(np.where(DIAG, p["c"] * (1 + p["kap"] * h(p)), p["a"] - p["delta"] * yA),
                       np.where(DIAG, 0, (p["b"] - p["delta"] * yB + p["one"] * one) * (1 + p["kap"] * h(p)) * dec))), S3, S4, SB)
run(Model("factor on y: [(a - delta) Mp+ + (b - delta + eta) rho^(m-2) S+] (1 + kap cos)", names, [1.9, 5.0, 5.6, 0.3, 2.8, 1.1, 1.1],
          lambda p: W2(np.where(DIAG, p["c"], p["a"] - p["delta"] * yA) * (1 + p["kap"] * h(p)),
                       np.where(DIAG, 0, (p["b"] - p["delta"] * yB + p["one"] * one) * dec * (1 + p["kap"] * h(p))))), S3, S4, SB)
