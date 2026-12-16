"""Coefficients of the best one-constant-freed versions of the lead's front formulas, k = 1..5 (see one_param.py)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen import columns, obj, p0, term_of  # noqa: E402
from vcommon import FIT, FS, SPEC, TEST, gram, score  # noqa: E402

R = json.loads((FS / "results_case6.json").read_text())["k"]
for k in range(1, 6):
    gs = R[str(k)][0]["groups"]
    terms = [term_of(SPEC[g]) for g in gs]
    x0 = p0(terms, "relax")
    labs = []
    for j, T in enumerate(terms):
        labs += [f"term {j + 1} decay along {T['adir'][i].tolist()} (aM, aS, |d|)" for i in range(len(T["aval"]))]
        labs += [f"term {j + 1} frequency along {T['wdir'][i].tolist()}" for i in range(len(T["wval"]))]
    best = None
    for i in range(len(x0)):
        def f(z):
            x = x0.copy(); x[i] = z
            return obj(x, terms, "relax")
        r = minimize_scalar(f, bounds=(x0[i] - 0.5, x0[i] + 0.5), method="bounded", options=dict(xatol=1e-7))
        if best is None or r.fun < best[0]:
            best = (r.fun, i, r.x)
    x = x0.copy(); x[best[1]] = best[2]
    F, V = columns(terms, x, "relax")
    G, b = gram(F, V, FIT)
    beta = np.linalg.lstsq(G, b, rcond=1e-12)[0]
    val = np.exp(best[2]) if "decay" in labs[best[1]] else np.degrees(best[2])
    print(f"k={k} groups {gs} [{', '.join(SPEC[g]['label'] + ' ' + SPEC[g]['value'] + ('+' if SPEC[g]['sign'] > 0 else '-') for g in gs)}]")
    print(f"   freed: {labs[best[1]]} -> {val:.4f}; fit {100 * best[0]:.4f} test {100 * score(F, V, beta, TEST):.4f}; beta {np.round(beta, 3).tolist()}")
