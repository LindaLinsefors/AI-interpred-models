"""Lead's front formula (rank 0) for k = 1..6 with ONE or TWO of its fixed constants (decay rate or frequency) freed,
the others kept at the lead's values.  Best single and best pair, fit on seed 41, scored on seed 42.
Run:  python -B one_param.py
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen import columns, obj, p0, term_of  # noqa: E402
from vcommon import FIT, FS, SPEC, TEST, gram, score  # noqa: E402


def names(terms):
    out = []
    for j, T in enumerate(terms):
        out += [f"term{j + 1}: decay {np.exp(a):.4f}" for a in T["aval"]]
        out += [f"term{j + 1}: freq {np.degrees(w):.2f} deg" for w in T["wval"]]
    return out


R = json.loads((FS / "results_case6.json").read_text())["k"]
for k in range(1, 7):
    terms = [term_of(SPEC[g]) for g in R[str(k)][0]["groups"]]
    x0 = p0(terms, "relax")
    nm = names(terms)
    base = obj(x0, terms, "relax")
    res = []
    for free in [(i,) for i in range(len(x0))] + list(combinations(range(len(x0)), 2)):
        def f(z):
            x = x0.copy(); x[list(free)] = z
            return obj(x, terms, "relax")
        r = minimize(f, x0[list(free)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-12, maxiter=400))
        x = x0.copy(); x[list(free)] = r.x
        F, V = columns(terms, x, "relax")
        G, b = gram(F, V, FIT)
        beta = np.linalg.lstsq(G, b, rcond=1e-12)[0]
        res.append((r.fun, 100 * score(F, V, beta, TEST), free, x.copy()))
    for n in (1, 2):
        rr = sorted([r for r in res if len(r[2]) == n])[0]
        desc = "; ".join(f"{nm[i]} -> " + (f"{np.exp(rr[3][i]):.4f}" if "decay" in nm[i] else f"{np.degrees(rr[3][i]):.2f} deg")
                         for i in rr[2])
        print(f"k={k} free {n}: fit {100 * base:.4f} -> {100 * rr[0]:.4f}, test {100 * rr[1]:.4f}  [{desc}]", flush=True)
