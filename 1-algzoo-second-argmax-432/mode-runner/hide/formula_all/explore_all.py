"""Exploration for formula_all.md: fit on seed 1, score on the test set (seed 2).
Per case, the quantities that are known:
  case 0 (x_t below S_(t-1)): Mp, Sp, aMp, aSp           (the same as M_t, S_t with their ages)
  case 1 (new runner-up):     Mp, Sp, S = x_t, aMp, aSp   (Sp is the old runner-up)
  case 2 (new maximum):       M = x_t, Mp, Sp, aMp, aSp   (Mp is now S_t; Sp the old runner-up)
Run:  python -B explore_all.py > explore_all.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_all import bench, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)
d, b = data(2_000_000, 1), bench(2)


def vals(q, c):
    if c == 0:
        return [P(q["Mp"]), P(q["Sp"])]
    if c == 1:
        return [P(q["Mp"]), P(q["Sp"]), P(q["S"])]
    return [P(q["M"]), P(q["Mp"]), P(q["Sp"])]


def cells(fit, q):
    f = np.zeros(len(q["y"]))
    for c in range(3):
        for aM in range(1, 10):
            for aS in range(1, 10):
                m = (fit["case"] == c) & (fit["aMp"] == aM) & (fit["aSp"] == aS)
                mq = (q["case"] == c) & (q["aMp"] == aM) & (q["aSp"] == aS)
                if m.sum() < 50 or not mq.any():
                    continue
                X = np.column_stack(vals({k: v[m] for k, v in fit.items()}, c))
                coef = np.linalg.lstsq(X, fit["y"][m], rcond=None)[0]
                f[mq] = np.column_stack(vals({k: v[mq] for k, v in q.items() if np.ndim(v)}, c)) @ coef
    return f


def st_formula(q):
    """The formula of formula_M_(t-1)_S_t.md, eq. 2 and 3, printed numbers (ages of M_t, S_t from the case)."""
    aM, aS = q["aM"], q["aS"]
    e = np.abs(aS - aM).astype(float)
    dec = 0.9735 ** np.maximum(np.minimum(aS, aM) - 2, 0)
    g = np.cos(W * (e - 2.84))
    M, S = P(q["Mp"]), P(q["S"])
    old = dec * (1.93 * M + (5.04 + 1.59 * g + 1.17 * (e == 1)) * S) - 1.17 * ((aM == 1) * M + (aS <= 1) * S)
    return np.where(q["case"] == 2, (5.65 + 1.59 * g) * M, old)


def harmonic(q, c, e0=None):
    """Per value: v, v cos(W e), v sin(W e), v [e = 1], with e = aMp (the age of M_(t-1) at the event)."""
    e = q["aMp"].astype(float)
    cols = []
    for v in vals(q, c):
        cols += [v, v * np.cos(W * e), v * np.sin(W * e), v * (e == 1)]
    return np.column_stack(cols)


def fit_case(fn, c):
    m = d["case"] == c
    X = fn({k: v[m] for k, v in d.items()}, c)
    return np.linalg.lstsq(X, d["y"][m], rcond=None)[0]


def score(label, f):
    v, r, cf = scores(f, b)
    print(f"{label:60s} left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in cf.values()))


if __name__ == "__main__":
    score("formula of formula_M_(t-1)_S_t.md (printed)", st_formula(b))
    score("free linear coefficients in every cell (case, aMp, aSp)", cells(d, b))

    # cases 1, 2 harmonic, case 0 the S_t formula
    f = st_formula(b).copy()
    for c in (1, 2):
        coef = fit_case(harmonic, c)
        m = b["case"] == c
        f[m] = harmonic({k: v[m] for k, v in b.items() if np.ndim(v)}, c) @ coef
        print(f"case {c} harmonic coefficients (per value: const, cos, sin, e=1):\n   {np.round(coef, 2)}")
    score("S_t formula in case 0; harmonic in e = aMp for cases 1, 2", f)
