"""Candidate formulas for formula_M_(t-2)_S_t.md: fitted on seed 1 (2M states), rounded to two decimals, scored on
seed 2 and seed 5 (5M states each).  The configuration "below" always uses eq. 3 of formula_M_(t-1)_S_t.md unchanged.
Run:  python -B candidates_mpp.py > candidates_mpp.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from explore_mpp import P, W, g, old              # noqa: E402
from fdata_mpp import CONFIGS, data, scores       # noqa: E402

h = lambda a, phi: np.cos(W * (a - phi))


def cols(q, kind, phi2=3.0):
    """Design columns for the configurations 'one over' and 'two over' (zero elsewhere)."""
    one, two = (q["conf"] == 1), (q["conf"] == 2)
    S, M, aM, aS = P(q["S"]), P(q["M"]), q["aM"], q["aS"]
    mix = 0.5 * (g(aM) + g(aM - 1))                       # = 0.93 cos(42.75 deg (aM - 3.34))
    c = {"one: level": one * S, "one: cos": one * S * mix, "one: aM = 2": one * S * (aM == 2),
         "two: S": two * S, "two: S, aS = 1": two * S * (aS == 1), "two: M": two * M, "two: M cos": two * M * h(aM, phi2),
         "two: M sin": two * M * np.sin(W * (aM - phi2))}
    sets = {"one: level only (amplitude, phase from the mixture)": ["one: level", "two: S", "two: S, aS = 1"],
            "one: level, cos": ["one: level", "one: cos", "two: S", "two: S, aS = 1"],
            "one: level, cos, aM = 2": ["one: level", "one: cos", "one: aM = 2", "two: S", "two: S, aS = 1"],
            "+ two: M": ["one: level", "one: cos", "one: aM = 2", "two: S", "two: S, aS = 1", "two: M"],
            "+ two: M cos": ["one: level", "one: cos", "one: aM = 2", "two: S", "two: S, aS = 1", "two: M", "two: M cos"],
            "+ two: M cos, sin (free phase)": ["one: level", "one: cos", "one: aM = 2", "two: S", "two: S, aS = 1", "two: M", "two: M cos", "two: M sin"]}
    return np.column_stack([c[k] for k in sets[kind]]), sets


def fixed_part(q):
    """The translated 'one over' cos and aM = 2 terms are fitted; 'below' is eq. 3 unchanged; the rest is 0."""
    return np.where(q["conf"] == 0, old(q["M"], q["S"], q["aM"], q["aS"]), 0.0)


def fixed_one(q, kind):
    """For 'level only': the mixture's amplitude and aM = 2 term are fixed (1.59 * 0.93 is in mix, 1.17 / 2)."""
    if not kind.startswith("one: level only"):
        return 0.0
    S, aM = P(q["S"]), q["aM"]
    return (q["conf"] == 1) * S * (1.59 * 0.5 * (g(aM) + g(aM - 1)) + 0.585 * (aM == 2))


if __name__ == "__main__":
    fit, tests = data(2_000_000, 1), {"seed 2": data(5_000_000, 2), "seed 5": data(5_000_000, 5)}
    print("configurations:", list(CONFIGS))
    _, sets = cols(fit, "+ two: M")
    for kind in sets:
        phis = np.arange(1.0, 6.01, 0.25) if kind == "+ two: M cos" else [3.0]
        best = None
        for phi in phis:
            X, _ = cols(fit, kind, phi)
            c = np.round(np.linalg.lstsq(X, fit["y"] - fixed_part(fit) - fixed_one(fit, kind), rcond=None)[0], 2)
            r = ((fit["y"] - fixed_part(fit) - fixed_one(fit, kind) - X @ c) ** 2).mean()
            if best is None or r < best[0]:
                best = (r, phi, c)
        _, phi, c = best
        print(f"\n{kind}: {len(c)} fitted numbers" + (f" + phase {phi}" if len(phis) > 1 else ""))
        print("   " + ", ".join(f"{k} {v}" for k, v in zip(sets[kind], c)))
        for name, b in tests.items():
            X, _ = cols(b, kind, phi)
            v, r, cf = scores(fixed_part(b) + fixed_one(b, kind) + X @ c, b)
            print(f"   {name}: left {v:.2%}, scale-free {r:.2%};  by configuration " + "  ".join(f"{x:.2%}" for x in cf.values()))
