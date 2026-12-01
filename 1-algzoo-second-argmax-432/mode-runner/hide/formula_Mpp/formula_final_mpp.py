"""The formulas of mode-runner/formula_M_(t-2)_S_t.md, with their printed numbers, scored on seed 2 and seed 5.

  values only (fitted on seed 1):  below a M+ + b S+;  one over c S+;  two over d M+ + f S+
  with the ages:  below = eq. 3 of formula_M_(t-1)_S_t.md (printed numbers, M_{t-2} in place of M_{t-1});
     one over (S_t = M_{t-2}):  (5.79 + 1.82 cos(42.75 deg (aM - 3.34)) + 0.78 [aM = 2]) S+
     two over (S_t > M_{t-2}):  (5.67 - 0.40 [aS = 1]) S+ + (1.05 + 1.34 cos(42.75 deg (aM - 3.25))) M+
Run:  python -B formula_final_mpp.py > formula_final_mpp.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from explore_mpp import P, W, g, old                          # noqa: E402
from fdata_mpp import CONFIGS, KS, data, extrapolate, scores  # noqa: E402

cosw = lambda a, phi: np.cos(W * (a - phi))


def final(q):
    M, S, aM, aS = P(q["M"]), P(q["S"]), q["aM"], q["aS"]
    one = (5.79 + 1.82 * cosw(aM, 3.34) + 0.78 * (aM == 2)) * S
    two = (5.67 - 0.40 * (aS == 1)) * S + (1.05 + 1.34 * cosw(aM, 3.25)) * M
    return np.select([q["conf"] == 0, q["conf"] == 1], [old(q["M"], q["S"], aM, aS), one], two)


def translated(q):
    """No fitted number: the mixture of the two cases of 'one over' with M_t replaced by S_t, and 'two over' likewise."""
    M, S, aM, aS = q["M"], q["S"], q["aM"], q["aS"]
    ones = np.ones_like(aM)
    one = 0.5 * old(S, S, aM, aM) + 0.5 * old(S, S, ones, aM)
    two = np.where(aS == 1, old(S, S, ones, ones), old(S, S, ones, 0 * ones))
    return np.select([q["conf"] == 0, q["conf"] == 1], [old(M, S, aM, aS), one], two)


def values_cols(q):
    M, S, c = P(q["M"]), P(q["S"]), q["conf"]
    return np.column_stack([(c == 0) * M, (c == 0) * S, (c == 1) * S, (c == 2) * M, (c == 2) * S])


def best_values(b):
    """Nearest-neighbour estimate of E[Var(y | M, S)] (the configuration is a function of the two values)."""
    from scipy.spatial import cKDTree
    half, d2 = np.full((len(b["y"]), len(KS)), np.nan), np.zeros((len(b["y"]), len(KS)))
    for c in range(3):
        idx = np.flatnonzero(b["conf"] == c)
        pts = np.column_stack([b["M"][idx], b["S"][idx]])
        dd, jj = cKDTree(pts).query(pts, k=[k + 1 for k in KS], workers=-1)
        half[idx], d2[idx] = (b["y"][idx][:, None] - b["y"][idx][jj]) ** 2 / 2, dd ** 2
    return extrapolate(half, d2, np.ones(len(b["y"]))) / b["y"].var()


if __name__ == "__main__":
    fit, tests = data(2_000_000, 1), {"seed 2": data(5_000_000, 2), "seed 5": data(5_000_000, 5)}
    cv = np.round(np.linalg.lstsq(values_cols(fit), fit["y"], rcond=None)[0], 2)
    print("configurations:", list(CONFIGS))
    print("values only, fitted numbers (below: M+, S+; one over: S+; two over: M+, S+):", cv)
    for name, b in tests.items():
        print(f"\n{name}: best function of the two values {best_values(b):.2%}")
        for label, f in (("values only", values_cols(b) @ cv), ("translated, no fitted number", translated(b)),
                         ("final formula", final(b))):
            v, r, cf = scores(f, b)
            print(f"   {label}: left {v:.2%}, scale-free {r:.2%};  by configuration " + "  ".join(f"{x:.2%}" for x in cf.values()))
    # the 'one over' coefficient per aM: free, final, translated
    b = tests["seed 2"]
    print("\n'one over': coefficient of S+ by aM: free (seed 1) / final formula / translated")
    for a in range(2, 10):
        m = (fit["conf"] == 1) & (fit["aM"] == a)
        c = (fit["y"][m] @ P(fit["S"][m])) / (P(fit["S"][m]) @ P(fit["S"][m]))
        tr = 0.5 * (5.65 + 1.59 * g(a)) + 0.5 * (0.76 + 5.04 + 1.59 * g(a - 1) + 1.17 * (a == 2))
        print(f"   aM = {a}: {c:.2f} / {5.79 + 1.82 * cosw(a, 3.34) + 0.78 * (a == 2):.2f} / {tr:.2f}")
    # how often x_t (not x_{t-1}) is the new maximum in 'one over'
    m = b["conf"] == 1
    print(f"\n'one over': share with x_t the new maximum {np.mean(b['aMt'][m] == 0):.4f}")
    print(f"'one over', the mean excess of the new maximum over S_t, per unit of S_t (S_t > 0.2): "
          f"{np.mean((b['Mt'] - b['S'])[m & (b['S'] > 0.2)]) / np.mean(b['S'][m & (b['S'] > 0.2)]):.3f}")
