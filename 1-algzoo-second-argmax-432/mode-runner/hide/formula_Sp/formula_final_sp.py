"""The formulas of mode-runner/formula_M_(t-1)_S_(t-1).md: fitted on seed 1, rounded to two decimals, and the rounded
formulas scored on the test set (seed 2) and a second test set (seed 5).  Also your form step by step, and a
diagnosis of the clock term in aMp by what x_t was (x_t is not one of the four quantities).

  e = |aSp - aMp|, a_new = min(aSp, aMp), dec = 0.9735^max(a_new - 2, 0), g(e) = cos(42.75 deg (e - 2.84))
  F5:  y = dec (a Mp+ + (b + G g(e) + d [e = 1]) Sp+) - d ([aMp = 1] Mp+ + [aSp = 1] Sp+)
  F6:  F5 + H (Mp+ - Sp+) cos(42.75 deg (aMp - 2.84))
  F7:  F5 + H (Mp+ - Sp+) cos(42.75 deg (aMp - c))          (H and c fitted)
  F6p: F5 + H (1 - Phi(Mp)) (Mp+ - Sp+) cos(42.75 deg (aMp - 2.84))      (Phi = cdf of N(0,1))
  F7p: F6p + K (Phi(Mp) - Phi(Sp)) (Mp+ - Sp+) cos(42.75 deg (aMp - 2.84))
Run:  python -B formula_final_sp.py > formula_final_sp.txt        (about 5 min; builds the second test set once)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_sp import CONFIGS, bench, best, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)


def parts(q):
    e = np.abs(q["aSp"] - q["aMp"]).astype(float)
    dec = 0.9735 ** np.maximum(np.minimum(q["aSp"], q["aMp"]) - 2, 0)
    Mp, Sp = P(q["Mp"]), P(q["Sp"])
    young = (q["aMp"] == 1) * Mp + (q["aSp"] == 1) * Sp
    return e, dec, Mp, Sp, young


def design(q, kind):
    e, dec, Mp, Sp, young = parts(q)
    a = q["aMp"].astype(float)
    if kind == "values":
        return np.column_stack([Mp, Sp])
    if kind == "literal":                                   # your form as written, on Sp+
        return np.column_stack([Mp, Sp, Sp * np.cos(W * (q["aSp"] - q["aMp"]))])
    if kind == "signed phase":
        dl = (q["aSp"] - q["aMp"]).astype(float)
        return np.column_stack([Mp, Sp, Sp * np.cos(W * dl), Sp * np.sin(W * dl)])
    if kind == "e phase":
        return np.column_stack([Mp, Sp, Sp * np.cos(W * e), Sp * np.sin(W * e)])
    cols = [dec * Mp, dec * Sp, dec * Sp * np.cos(W * (e - 2.84)), dec * Sp * (e == 1), -young]
    if kind == "F6":
        cols.append((Mp - Sp) * np.cos(W * (a - 2.84)))
    if kind == "F7":
        cols += [(Mp - Sp) * np.cos(W * a), (Mp - Sp) * np.sin(W * a)]
    if kind in ("F6p", "F7p"):                              # weighted by the chance that x_t is a new maximum / runner-up
        gap = (Mp - Sp) * np.cos(W * (a - 2.84))
        cols.append((1 - ndtr(q["Mp"])) * gap)
        if kind == "F7p":
            cols.append((ndtr(q["Mp"]) - ndtr(q["Sp"])) * gap)
    return np.column_stack(cols)


if __name__ == "__main__":
    d = data(2_000_000, 1)
    benches = {"test set (seed 2)": bench(2), "second test set (seed 5)": bench(5)}
    for name, b in benches.items():
        v, r, c = best(b)
        print(f"{name}: best possible {v:.2%}, scale-free {r:.2%};  best function of the two values {best(b, 'vals')[0]:.2%}")
        print("   best by configuration:", "  ".join(f"{x:.2%}" for x in c.values()))
    print("configurations:", list(CONFIGS))

    print("\n#### formulas (fitted on seed 1; the scored versions use the printed, rounded constants)")
    for kind in ("values", "literal", "signed phase", "e phase", "F5", "F6", "F7", "F6p", "F7p"):
        coef = np.linalg.lstsq(design(d, kind), d["y"], rcond=None)[0]
        extra = ""
        if kind == "F7":                                        # rewrite as amplitude and phase, then round
            H, c = np.hypot(coef[5], coef[6]), np.degrees(np.arctan2(coef[6], coef[5])) / 42.75
            H, c = round(H, 2), round(c, 2)
            coef = np.r_[np.round(coef[:5], 2), H * np.cos(W * c), H * np.sin(W * c)]
            extra = f"  -> H = {H}, c = {c}"
        else:
            coef = np.round(coef, 2)
        print(f"\n{kind}: printed coefficients {coef[:5] if kind == 'F7' else coef}{extra}")
        for name, b in benches.items():
            v, r, cf = scores(design(b, kind) @ coef, b)
            print(f"   {name}: left {v:.2%}, scale-free {r:.2%};  by configuration " + "  ".join(f"{x:.2%}" for x in cf.values()))

    print("\n#### diagnosis: F5 + the clock term in aMp, fitted separately by what x_t was (seed 1)")
    for label, g in (("x_t below S_(t-1)", d["case"] == 0), ("x_t a new runner-up", d["case"] == 1), ("x_t a new maximum", d["case"] == 2)):
        q = {k: v[g] for k, v in d.items()}
        c = np.linalg.lstsq(design(q, "F7"), q["y"], rcond=None)[0]
        H, ph = np.hypot(c[5], c[6]), np.degrees(np.arctan2(c[6], c[5])) / 42.75
        print(f"   {label:22s} share {g.mean():.3f}: clock term {H:.2f} (Mp+ - Sp+) cos(42.75 (aMp - {ph:.2f}))")
