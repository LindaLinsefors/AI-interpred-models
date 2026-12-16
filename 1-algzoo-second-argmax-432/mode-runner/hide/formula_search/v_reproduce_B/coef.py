"""Printed vs refit coefficients, and the spread of scores under random rounding (v_reproduce_B).
python -B coef.py "<case>" k
"""
import re
import sys

sys.dont_write_bytecode = True
import numpy as np

from gen import collect, CASES
from parse import read_md, parse_formula, split_top
from run import MD, refit, design, env, chunks


def amp_phase(f, beta):
    """Per term: (decimals, amplitude, phase in steps or None, omega in rad/step or None),
    in the printed form A*cos(omega*(U - phi))."""
    out, j = [], 0
    for t, s in zip(f["terms"], split_top(f["conv"])):
        raw = re.match(r"^-?([\d.]+)\*", s).group(1)
        d = len(raw.split(".")[1]) if "." in raw else 0
        if t["ncos"]:
            om = float(re.search(r"COS\(([\d.]+)\*DEG", t["cols"][0]).group(1)) * np.pi / 180
            c, ph = np.hypot(beta[j], beta[j + 1]), np.arctan2(beta[j + 1], beta[j]) / om
            out.append((d, c, ph, om))
            j += 2
        else:
            out.append((d, beta[j], None, None))
            j += 1
    return out


def printed_ap(f):
    out = []
    for t in f["terms"]:
        if t["ncos"]:
            m = re.search(r"COS\(([\d.]+)\*DEG\*\((.*) ([+-]) ([\d.]+)\)\)", t["rest"])
            om = float(m.group(1)) * np.pi / 180
            ph = -float(m.group(4)) if m.group(3) == "+" else float(m.group(4))
            out.append((t["coef"], ph, om))
        else:
            out.append((t["coef"], None, None))
    return out


def to_beta(ap):
    b = []
    for c, ph, om in ap:
        b += [c * np.cos(om * ph), c * np.sin(om * ph)] if ph is not None else [c]
    return np.array(b)


def score(f, b, q):
    sse = 0.0
    for sl in chunks(len(q["y"])):
        sse += np.sum((q["y"][sl] - design(f, env(q, sl), sl.stop - sl.start) @ b) ** 2)
    return 100 * sse / len(q["y"]) / q["y"].var()


def main():
    case, k = sys.argv[1], int(sys.argv[2])
    i = list(CASES).index(case)
    f = parse_formula({r[0]: r for r in read_md(MD, [case])[case]["rows"]}[k][3])
    qf = collect(case, 2_100_000, 1101 + i)
    qt = collect(case, 2_100_000, 2101 + i)
    rt, _, _, _, beta = refit(f, qf, qt)
    mine, pr = amp_phase(f, beta), printed_ap(f)
    print(f"{case} k={k}: refit {100 * rt:.4f}%; printed (my parse) {score(f, to_beta(pr), qt):.4f}%")
    print("term | printed A, phi | refit A, phi")
    for n, ((d, c, ph, om), (pc, pph, _)) in enumerate(zip(mine, pr)):
        if ph is not None and np.sign(c) != np.sign(pc):
            c, ph = -c, ph + np.pi / om
        if ph is not None:
            per = 2 * np.pi / om
            ph = pph + ((ph - pph + per / 2) % per - per / 2)
        print(f"{n + 1} | {pc:.4f}, {pph if pph is None else round(pph, 2)} | {c:.4f}, "
              f"{ph if ph is None else round(ph, 3)}")
    rng = np.random.default_rng(31)
    sc = []
    for _ in range(20):
        ap = []
        for (d, c, ph, om) in mine:
            c2 = c + rng.uniform(-0.5, 0.5) * 10.0 ** (-d)
            ap.append((c2, None if ph is None else ph + rng.uniform(-0.005, 0.005), om))
        sc.append(score(f, to_beta(ap), qt))
    print(f"refit + random rounding-size errors (20 draws): min {min(sc):.4f}%, median "
          f"{np.median(sc):.4f}%, max {max(sc):.4f}%")


if __name__ == "__main__":
    main()
