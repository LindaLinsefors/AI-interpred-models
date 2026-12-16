"""Is the gap between printed-coefficient and refit scores caused by rounding?
Refit a formula (seed 11, first 700k states), write each cosine as A cos(w(u - phi)), round every
number to the decimals printed in pareto_fronts.md, and score on seed 13 (first 700k states):
exact refit, rounded refit, phases rounded only, amplitudes rounded only, printed coefficients."""
import re
import sys
sys.dont_write_bytecode = True
import numpy as np
import formulas as F
from score import load, ev

N = 700_000
JOBS = [("01", 4), ("01", 5), ("01", 8), ("01", 9), ("01", 21), ("10", 9), ("10", 16), ("10", 19)]


def decimals(x):
    return len(x.split(".")[1]) if "." in x else 0


def sub(q):
    return {k: v[:N] for k, v in q.items()}


for case, k in JOBS:
    fit, test = sub(load(11, case)), sub(load(13, case))
    rows, _ = F.read_case(case)
    r = next(r for r in rows if r["k"] == k)
    terms = [F.parse_term(*t) for t in F.split_terms(r["formula"])]
    cols = [c for t in terms for c in t["cols"]]
    Xf = np.stack([ev(c, fit) for c in cols], 1)
    beta = np.linalg.lstsq(Xf, fit["y"], rcond=None)[0]
    Xt = np.stack([ev(c, test) for c in cols], 1)
    vt = test["y"].var()
    score = lambda b: np.mean((test["y"] - Xt @ b) ** 2) / vt
    # printed numbers' decimals per term
    out = {}
    for mode in ("both", "phase", "amp"):
        b, i = [], 0
        for t in terms:
            dc = decimals(re.match(r"([\d.]+)", t["text"]).group(1)) if re.match(r"[\d.]+·", t["text"]) else 4
            if t["cos"] is None:
                c = beta[i]
                b.append(round(c, dc) if mode in ("both", "amp") else c)
                i += 1
            else:
                c, s = beta[i], beta[i + 1]
                w = t["cos"]["omega"] * np.pi / 180
                A, phi = np.hypot(c, s), np.arctan2(s, c) / w
                if mode in ("both", "amp"):
                    A = round(A, dc)
                if mode in ("both", "phase"):
                    phi = round(phi, 2)
                b += [A * np.cos(w * phi), A * np.sin(w * phi)]
                i += 2
        out[mode] = score(np.array(b))
    printed = np.mean((test["y"] - ev(F.to_numpy(r["formula"]), test)) ** 2) / vt
    print(f"case {case} k={k:2d}: refit {100*score(beta):.4f}%  rounded {100*out['both']:.4f}%  "
          f"phases only {100*out['phase']:.4f}%  amplitudes only {100*out['amp']:.4f}%  "
          f"printed {100*printed:.4f}%  lead test2 {r['test2']}  max|coef| {np.abs(beta).max():.1f}")
