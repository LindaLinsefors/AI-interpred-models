"""The lead's reference formulas (coefficients from lead_models.py, stored in lead_models.npz)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)


def design_harm43(q, rho=0.98):
    diag, after, before = q["aS"] == q["aMp"], q["aS"] < q["aMp"], q["aS"] > q["aMp"]
    e = np.where(diag, q["aMp"], np.abs(q["aS"] - q["aMp"])).astype(float)
    m = np.minimum(q["aS"], q["aMp"])
    Mp, S = P(q["Mp"]), P(q["S"])
    h1 = [np.ones(len(e)), np.cos(W * e), np.sin(W * e)]
    h2 = h1 + [np.cos(2 * W * e), np.sin(2 * W * e)]
    cols = [Mp * f * diag for f in h1]
    for conf, young in ((after, (0, 1)), (before, (1,))):
        main = conf & (m >= 2)
        dec = np.where(m >= 2, rho ** (m - 2.0), 0.0)
        cols += [Mp * f * main for f in h1] + [S * dec * f * main for f in h2]
        for k in young:
            g = conf & (m == k)
            cols += [Mp * f * g for f in h1] + [S * f * g for f in h2]
    return np.column_stack(cols)


def _load():
    return dict(np.load(HERE / "lead_models.npz"))


def values3(q):
    c = _load()["values3"]
    eq = q["aS"] == q["aMp"]
    return np.where(eq, c[2] * P(q["Mp"]), c[0] * P(q["Mp"]) + c[1] * P(q["S"]))


def cells(q):
    z = _load()
    return z["cells_A"][q["aMp"], q["aS"]] * P(q["Mp"]) + z["cells_B"][q["aMp"], q["aS"]] * P(q["S"])


def harm43(q):
    return design_harm43(q) @ _load()["harm43"]


FORMULAS = {"values only": (3, values3), "free table per cell of the two ages": (170, cells),
            "harmonic, A harm1, B harm2, per group": (43, harm43)} if (HERE / "lead_models.npz").exists() else {}
