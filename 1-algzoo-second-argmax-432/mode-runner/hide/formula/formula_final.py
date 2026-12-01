"""The two formulas of mode-runner/formula_M_(t-1)_S_t.md, implemented exactly as printed there (rounded constants), scored on
the two test sets; and the coefficient of S_t+ by e from free fits against the formula's.

  values only:   zeta = 1.63 Mp+ + 5.67 S+                      if S_t < M_(t-1)
                 zeta = 6.17 Mp+                                if S_t = M_(t-1)  (x_t is a new maximum, a_S = a_M)
  with the ages: zeta = (5.65 + 1.59 g(a_M)) Mp+                if a_S == a_M
                 zeta = 0.9735^[a_new - 2]+ (1.93 Mp+ + (5.04 + 1.59 g(e) + 1.17 [e = 1]) S+)
                        - 1.17 ([a_M = 1] Mp+ + [a_S <= 1] S+)      otherwise  (there a_S <= 1 implies a_S < a_M)
  g(e) = cos(42.75 deg (e - 2.84)),  e = |a_S - a_M| (a_M on the diagonal),  a_new = min(a_S, a_M)
zeta in units of w_4; Mp = M_(t-1), a_M = age of M_(t-1), a_S = age of S_t, ages counted back from step t.

Run:  python -B formula_final.py > formula_final.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_candidates import bench2                     # noqa: E402
from fdata import VAR_Y, bench, data, report, lack     # noqa: E402

P = lambda a: np.maximum(a, 0)
g = lambda e: np.cos(np.radians(42.75 * (e - 2.84)))


def values_only(Mp, S, aM, aS):
    return np.where(aS == aM, 6.17 * P(Mp), 1.63 * P(Mp) + 5.67 * P(S))


def with_ages(Mp, S, aM, aS):
    diag = aS == aM
    e = np.where(diag, aM, np.abs(aS - aM))
    a_new = np.minimum(aS, aM)
    off = 0.9735 ** np.maximum(a_new - 2, 0) * (1.93 * P(Mp) + (5.04 + 1.59 * g(e) + 1.17 * (e == 1)) * P(S)) \
        - 1.17 * ((aM == 1) * P(Mp) + (aS <= 1) * P(S))
    return np.where(diag, (5.65 + 1.59 * g(aM)) * P(Mp), off)


def scores():
    for bname, b in (("test set (seed 2)", bench()), ("fresh test set (seed 5)", bench2())):
        pos = b["S"] > 0.2
        rv = (b["y"][pos] / b["Mp"][pos]).var()
        print(f"\n######## {bname}: best possible {b['v_ages'].mean() / VAR_Y['normal']:.2%} left; "
              f"y / M_(t-1) on S_t > 0.2: {(b['v_ages'][pos] / b['Mp'][pos] ** 2).mean() / rv:.2%}")
        for name, fn in (("values only", values_only), ("with the ages", with_ages)):
            f = fn(b["Mp"], b["S"], b["aMp"], b["aS"])
            L = lack(f, b)
            print(f"{name}: left {(b['v_ages'].mean() + L.mean()) / VAR_Y['normal']:.2%};  y / M_(t-1) on S_t > 0.2: "
                  f"{((b['v_ages'][pos] + L[pos]) / b['Mp'][pos] ** 2).mean() / rv:.2%}")
            if bname.startswith("test"):
                report(f, b, name)


def free_coefficients():
    """The free coefficient of S+ by e (the coefficient of Mp+ held at the formula's), against the formula."""
    d = data(2_000_000, 11)
    diag, after, before = d["aS"] == d["aMp"], d["aS"] < d["aMp"], d["aS"] > d["aMp"]
    e = np.where(diag, d["aMp"], np.abs(d["aS"] - d["aMp"]))
    a_new = np.minimum(d["aS"], d["aMp"])
    dec = 0.9735 ** np.maximum(a_new - 2, 0)
    young_S = ~diag & (d["aS"] <= 1)
    young = (d["aMp"] == 1) * P(d["Mp"]) * ~diag + young_S * P(d["S"])
    print("\ncoefficient of S+ (on the diagonal: of M_(t-1)+) by e = 1..9: free fit for each e (seed 11) | the formula")
    groups = {"runner-up after, a_new >= 2": after & (a_new >= 2), "runner-up before, a_new >= 2": before & (a_new >= 2),
              "x_t new runner-up (a_S = 0)": d["aS"] == 0, "runner-up after, a_S = 1": after & (d["aS"] == 1),
              "runner-up before, a_M = 1": before & (d["aMp"] == 1), "x_t new maximum (diagonal)": diag}
    for name, grp in groups.items():
        free, form = [], []
        for k in range(1, 10):
            s = grp & (e == k)
            if s.sum() < 2000:
                free.append(np.nan); form.append(np.nan); continue
            if name.startswith("x_t new maximum"):
                free.append(np.linalg.lstsq(P(d["Mp"][s])[:, None], d["y"][s], rcond=None)[0][0]); form.append(5.65 + 1.59 * g(k))
                continue
            # y + 1.17 young - dec 1.93 Mp+ = dec B S+ : solve for B with the formula's M-term and young step
            r = d["y"][s] + 1.17 * young[s] - dec[s] * 1.93 * P(d["Mp"][s])
            ys = young_S[s].mean()                                   # 1 for the young runner-up groups, else 0
            c = np.linalg.lstsq((dec[s] * P(d["S"][s]))[:, None], r, rcond=None)[0][0]
            free.append(c - 1.17 * ys / dec[s].mean()); form.append(5.04 + 1.59 * g(k) + 1.17 * (k == 1) - 1.17 * ys / dec[s].mean())
        print(f"  {name:30s} " + " ".join(f"{v:5.2f}" for v in free) + "   |   " + " ".join(f"{v:5.2f}" for v in form))


if __name__ == "__main__":
    scores()
    free_coefficients()
