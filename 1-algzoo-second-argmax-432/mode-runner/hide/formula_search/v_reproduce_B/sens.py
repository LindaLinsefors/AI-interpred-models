"""Two side checks (v_reproduce_B).

1. Rounding: refit, then round the refit amplitudes to the printed number of decimals and the
   phases to 2 decimals (steps), and score. If this reproduces the gap between the printed and
   refit scores, the gap is rounding of the printed coefficients.
2. Convention for S_{t-2} at t = 2 (value 0, age 2): refit with the age set to 3 or 0 instead.
python -B sens.py "<case>" k1,k2,...
"""
import re
import sys

sys.dont_write_bytecode = True
import numpy as np

from gen import collect, CASES
from parse import read_md, parse_formula, split_top
from run import MD, refit, design, env, chunks


def rounded_score(f, beta, q):
    """Score of the refit with amplitudes/phases rounded as in the printed text."""
    j, coefs = 0, []
    for t, s in zip(f["terms"], split_top(f["conv"])):
        raw = re.match(r"^-?([\d.]+)\*", s).group(1)
        d = len(raw.split(".")[1]) if "." in raw else 0
        if t["ncos"]:
            om = float(re.search(r"COS\(([\d.]+)\*DEG", t["cols"][0]).group(1)) * np.pi / 180
            bc, bs = beta[j], beta[j + 1]
            c, ph = np.hypot(bc, bs), np.arctan2(bs, bc) / om
            c, ph = round(c, d), round(ph, 2)
            coefs += [c * np.cos(om * ph), c * np.sin(om * ph)]
            j += 2
        else:
            coefs.append(round(beta[j], d))
            j += 1
    coefs = np.array(coefs)
    sse = 0.0
    for sl in chunks(len(q["y"])):
        X = design(f, env(q, sl), sl.stop - sl.start)
        sse += np.sum((q["y"][sl] - X @ coefs) ** 2)
    return 100 * sse / len(q["y"]) / q["y"].var()


def main():
    case, ks = sys.argv[1], [int(k) for k in sys.argv[2].split(",")]
    n = 2_100_000
    i = list(CASES).index(case)
    rows = {r[0]: r for r in read_md(MD, [case])[case]["rows"]}
    qf = collect(case, n, 1101 + i)
    qt = collect(case, n, 2101 + i)
    for k in ks:
        f = parse_formula(rows[k][3])
        rt, _, _, _, beta = refit(f, qf, qt)
        print(f"{case} k={k}: refit {100 * rt:.4f}%, refit rounded like the text "
              f"{rounded_score(f, beta, qt):.4f}%", flush=True)
        if any(a == "aS2" for t in f["terms"] for a in t["ages"]):
            for alt in (3, 0):
                q2f, q2t = dict(qf), dict(qt)
                for q2 in (q2f, q2t):
                    q2["aS2"] = np.where(q2["t"] == 2, alt, q2["aS2"])
                rt2 = refit(f, q2f, q2t)[0]
                print(f"   a(S_(t-2)) = {alt} at t = 2: refit {100 * rt2:.4f}%", flush=True)


if __name__ == "__main__":
    main()
