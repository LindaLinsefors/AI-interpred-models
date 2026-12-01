"""The formulas of mode-runner/formula_all.md: fitted on seed 1 (2,000,000 states), rounded to two decimals, and
the rounded formulas scored on the test set (seed 2) and the second test set (seed 5).

Case 0 (x_t below S_(t-1)): eq. 3 of formula_M_(t-1)_S_t.md with the printed numbers (M_t = M_(t-1), S_t = S_(t-1)).
Event cases, x_t a new runner-up (case 1) or a new maximum (case 2):
  N = x_t+ (case 1) or M_(t-1)+ (case 2), the new runner-up;  R = S_(t-1)+, the old runner-up;
  e = aMp,  eR = |aSp - aMp|,  g(u) = cos(42.75 deg (u - 2.84))
  y = [case 1] (m + m1 [e = 1]) M_(t-1)+  +  (n + G g(e) + B [e = 1]) N
      + (r - H g(e) - D [e = 1] + K g(eR) + L [eR = 1] - Y1 [aSp = 1] + Y2 [aSp = 2]) R
  n, G, B, r, H, D per case; K, L, Y1, Y2 shared.
Run:  python -B formula_final_all.py > formula_final_all.txt        (about 2 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_all import CONFIGS, VAR_Y, bench, data, scores     # noqa: E402
from explore_all import cells, st_formula                     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)
g = lambda u: np.cos(W * (u - 2.84))


def columns(q, kind):
    """Columns for the event states of q (case 1 or 2), in a fixed order shared by both cases."""
    c1, c2 = (q["case"] == 1) * 1.0, (q["case"] == 2) * 1.0
    e, eR = q["aMp"].astype(float), np.abs(q["aSp"] - q["aMp"]).astype(float)
    one, Mp = (e == 1) * 1.0, P(q["Mp"])
    N, R = np.where(q["case"] == 1, P(q["S"]), Mp), P(q["Sp"])
    if kind == "values":                         # no ages: per case, linear in the values it knows
        return {"case1 Mp": c1 * Mp, "case1 Sp": c1 * R, "case1 x": c1 * N, "case2 M": c2 * P(q["M"]), "case2 Mp": c2 * Mp, "case2 Sp": c2 * R}
    cols = {"m": c1 * Mp}
    for name, ci in (("1", c1), ("2", c2)):
        cols.update({f"n{name}": ci * N, f"G{name}": ci * N * g(e), f"B{name}": ci * N * one,
                     f"r{name}": ci * R, f"H{name}": -ci * R * g(e), f"D{name}": -ci * R * one})
    if kind in ("history", "final"):
        cols.update({"K": R * g(eR), "L": R * (eR == 1), "Y1": -R * (q["aSp"] == 1), "Y2": R * (q["aSp"] == 2)})
    if kind == "final":
        cols["m1"] = c1 * Mp * one
    return cols


def fit(kind, d):
    m = d["case"] > 0
    cols = columns({k: v[m] for k, v in d.items()}, kind)
    coef = np.linalg.lstsq(np.column_stack(list(cols.values())), d["y"][m], rcond=None)[0]
    return dict(zip(cols, np.round(coef, 2)))


def predict(coef, kind, b, case0=st_formula):
    f = case0(b).copy()
    m = b["case"] > 0
    cols = columns({k: v[m] for k, v in b.items() if np.ndim(v)}, kind)
    f[m] = sum(coef[k] * cols[k] for k in coef)
    return f


def values_case0(fitd):
    m = fitd["case"] == 0
    c = np.round(np.linalg.lstsq(np.column_stack([P(fitd["Mp"][m]), P(fitd["Sp"][m])]), fitd["y"][m], rcond=None)[0], 2)
    print(f"   case 0, values only: {c[0]} M_(t-1)+ + {c[1]} S_(t-1)+")
    return lambda b: c[0] * P(b["Mp"]) + c[1] * P(b["Sp"])


if __name__ == "__main__":
    d = data(2_000_000, 1)
    benches = {"seed 2": bench(2), "seed 5": bench(5)}
    print("configurations:", list(CONFIGS))
    for name, b in benches.items():
        V, pos = b["v"], b["S"] > 0.2
        print(f"{name}: best possible {V.mean() / VAR_Y:.2%}, scale-free {(V[pos] / b['Mp'][pos] ** 2).mean() / (b['y'][pos] / b['Mp'][pos]).var():.2%};  by configuration "
              + "  ".join(f"{V[c(b)].mean() * c(b).mean() / VAR_Y:.2%}" for c in CONFIGS.values()) + ";  shares "
              + "  ".join(f"{c(b).mean():.3f}" for c in CONFIGS.values()))

    def show(label, fn):
        print(f"\n{label}")
        for name, b in benches.items():
            v, r, cf = scores(fn(b), b)
            print(f"   {name}: left {v:.2%}, scale-free {r:.2%};  by configuration " + "  ".join(f"{x:.2%}" for x in cf.values()))

    show("free linear coefficients in every cell (case, aMp, aSp)", lambda b: cells(d, b))
    show("formula_M_(t-1)_S_t.md, eq. 2 and 3, printed numbers", st_formula)
    v0 = values_case0(d)
    coef = fit("values", d)
    show(f"values only, per case: {coef}", lambda b: predict(coef, "values", b, v0))
    for kind in ("basic", "history", "final"):
        coef = fit(kind, d)
        show(f"{kind} ({len(coef)} numbers for the event cases): {coef}", lambda b, c=coef, k=kind: predict(c, k, b))
