"""The formulas of mode-runner/formula_M_t_S_t.md: fitted on seed 1 (2,000,000 states), rounded to two decimals,
and the rounded formulas scored on the test set (seed 2) and the second test set (seed 5).

  e = |aS - aM|, a_new = min(aS, aM), dec = 0.9735^max(a_new - 2, 0), g = cos(42.75 deg (e - 2.84)), new = [aM = 0]
  translated (the formula of formula_M_(t-1)_S_t.md, eq. 2 and 3, with M_t in place of M_(t-1), printed numbers):
     new:  (5.65 + 1.59 g) S+
     else: dec (1.93 M+ + (5.04 + 1.59 g + 1.17 [e = 1]) S+) - 1.17 ([aM = 1] M+ + [aS <= 1] S+)
Run:  python -B formula_final_mt.py > formula_final_mt.txt        (about 1 min once the test sets exist)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_mt import CONFIGS, bench, best, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)


def parts(q):
    e = np.abs(q["aS"] - q["aM"]).astype(float)
    dec = 0.9735 ** np.maximum(np.minimum(q["aS"], q["aM"]) - 2, 0)
    new = (q["aM"] == 0).astype(float)
    return e, dec, new, P(q["M"]), P(q["S"])


def translated(q):
    e, dec, new, M, S = parts(q)
    g = np.cos(W * (e - 2.84))
    old = dec * (1.93 * M + (5.04 + 1.59 * g + 1.17 * (e == 1)) * S) - 1.17 * ((q["aM"] == 1) * M + (q["aS"] <= 1) * S)
    return np.where(new == 1, (5.65 + 1.59 * g) * S, old)


def design(q, kind):
    e, dec, new, M, S = parts(q)
    d = (q["aS"] - q["aM"]).astype(float)
    if kind == "values":
        return np.column_stack([M, S])
    if kind == "literal":                                       # your form as written, on S+
        return np.column_stack([M, S, S * np.cos(W * d)])
    if kind == "literal, phase":
        return np.column_stack([M, S, S * np.cos(W * d), S * np.sin(W * d)])
    g = np.cos(W * (e - 2.84))
    old = 1 - new
    cols = [old * dec * M, old * dec * S, old * dec * S * g, old * dec * S * (e == 1),
            -old * ((q["aM"] == 1) * M + (q["aS"] <= 1) * S), new * S, new * S * g]
    if kind == "translated":                                    # 1.59 and 1.17 shared as in the printed formula
        X = np.column_stack(cols)
        return np.column_stack([X[:, 0], X[:, 1], X[:, 2] + X[:, 6], X[:, 3] + X[:, 4], X[:, 5]])
    if kind == "translated, free":                              # own cosine and own numbers on the diagonal
        return np.column_stack(cols)
    if kind == "translated, + M_t at a new maximum":
        X = design(q, "translated")
        return np.column_stack([X, new * M])
    if kind == "one level":                                     # the diagonal with the level of the other configurations
        return np.column_stack([cols[0], cols[1] + cols[5], cols[2] + cols[6], cols[3] + cols[4]])
    raise ValueError(kind)


def cells(fit, q):
    """Free coefficients of M+ and S+ in every cell (aM, aS), fitted on `fit`, applied to q."""
    f = np.zeros(len(q["M"]))
    for aM in range(10):
        for aS in range(10):
            m, mq = (fit["aM"] == aM) & (fit["aS"] == aS), (q["aM"] == aM) & (q["aS"] == aS)
            if m.sum() < 50 or not mq.any():
                continue
            c = np.linalg.lstsq(np.column_stack([P(fit["M"][m]), P(fit["S"][m])]), fit["y"][m], rcond=None)[0]
            f[mq] = np.column_stack([P(q["M"][mq]), P(q["S"][mq])]) @ c
    return f


if __name__ == "__main__":
    d = data(2_000_000, 1)
    benches = {"test set (seed 2)": bench(2), "second test set (seed 5)": bench(5)}
    for name, b in benches.items():
        v, r, c = best(b)
        print(f"{name}: best possible {v:.2%}, scale-free {r:.2%};  best function of the two values {best(b, 'vals')[0]:.2%}")
        print("   best by configuration:", "  ".join(f"{x:.2%}" for x in c.values()))
        print("   shares:", "  ".join(f"{k} {f(b).mean():.3f}" for k, f in CONFIGS.items()))
    print("configurations:", list(CONFIGS))

    def show(label, fs):
        print(f"\n{label}")
        for name, b in benches.items():
            v, r, cf = scores(fs(b), b)
            print(f"   {name}: left {v:.2%}, scale-free {r:.2%};  by configuration " + "  ".join(f"{x:.2%}" for x in cf.values()))

    show("translated, printed numbers of formula_M_(t-1)_S_t.md", translated)
    show("free coefficients of M+ and S+ in every cell of the two ages (fit seed 1)", lambda b: cells(d, b))
    for kind in ("values", "literal", "literal, phase", "translated", "translated, free", "translated, + M_t at a new maximum", "one level"):
        coef = np.round(np.linalg.lstsq(design(d, kind), d["y"], rcond=None)[0], 2)
        show(f"{kind}: {len(coef)} fitted numbers {coef}", lambda b, k=kind, c=coef: design(b, k) @ c)

    # the size of the new maximum at its own step: does M_t enter at aM = 0, beyond S_t and the two ages?
    q = {k: v[d["aM"] == 0] for k, v in d.items()}
    r = q["y"] - translated(q)
    print("\nat a new maximum: residual of the translated formula regressed on M_t+ - S_t+ per age of S_t:")
    for aS in range(1, 10):
        m = q["aS"] == aS
        gap = P(q["M"][m]) - P(q["S"][m])
        print(f"   aS = {aS}: slope {np.polyfit(gap, r[m], 1)[0]:+.3f}  (n = {m.sum()})")
