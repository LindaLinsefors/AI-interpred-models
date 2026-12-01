"""Exploration 4: the x_t term weighted by the probability that x_t is a new maximum, 1 - Phi(M_(t-1))
(N(0,1) inputs), and by the probability of a new runner-up, Phi(M_(t-1)) - Phi(S_(t-1)).  Fit seed 1, test seed 2.
Run:  python -B explore4_sp.py > explore4_sp.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_sp import bench, data, scores     # noqa: E402
from formula_final_sp import design          # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)
d, b = data(2_000_000, 1), bench(2)


def des(q, kind):
    X = design(q, "F5")
    g = (P(q["Mp"]) - P(q["Sp"])) * np.cos(W * (q["aMp"] - 2.84))
    pmax, prun = 1 - ndtr(q["Mp"]), ndtr(q["Mp"]) - ndtr(q["Sp"])
    extra = {"gap": [g], "pmax gap": [pmax * g], "pmax gap + prun gap": [pmax * g, prun * g]}[kind]
    return np.column_stack([X] + extra)


for kind in ("gap", "pmax gap", "pmax gap + prun gap"):
    c = np.linalg.lstsq(des(d, kind), d["y"], rcond=None)[0]
    v, r, cf = scores(des(b, kind) @ c, b)
    print(f"F5 + {kind:22s} {len(c)} par: left {v:.2%}, scale-free {r:.2%};  coefficients {np.round(c, 3)}")
