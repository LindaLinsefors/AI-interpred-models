"""Step 4: L1 (lasso) as a cross-check of the greedy and beam selections.

Lasso path on the whitened training problem (columns scaled to unit norm), then for every support the least-squares
refit on train ("relaxed lasso") scored on val.  Two dictionaries of the kind of select_beam.py: one with 4
frequencies and 2 decay rates, and one with the network's constants only (omega = 42.75 deg, rho = 0.9735), whose
amplitudes are its only parameters.  (The large dictionary of select_all.py, 14,510 terms, took over 10 minutes.)

Run:  python -B select_lasso.py > select_lasso.txt     (about 2 min)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import columns, dictionary, fit, label, left, load, n_consts     # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
Wt, Wv = load("train"), load("val")
DICTS = {"4 omegas (36, 40, 42.75, 46), 2 rhos (0.95, 0.9735)": dictionary((36, 40, 42.75, 46), (0.95, 0.9735), extra=False),
         "network constants (42.75 deg, 0.9735)": dictionary((42.75,), (0.9735,), extra=False)}
for name, terms in DICTS.items():
    Zt = columns(Wt, [(t["value"], t["g"]) for t in terms])
    Zv = columns(Wv, [(t["value"], t["g"]) for t in terms])
    s = np.linalg.norm(Zt, axis=0)
    alphas, coefs, _ = lasso_path(Zt / s, Wt["w"], n_alphas=60, eps=1e-5, max_iter=5_000, tol=1e-4)
    print(f"\n{name}: {len(terms):,} terms")
    print("  amplitudes  parameters  train (refit)  val (refit)")
    best, seen = {}, set()
    for i in range(len(alphas)):
        sel = list(np.flatnonzero(coefs[:, i]))
        if not sel or tuple(sel) in seen or len(sel) > 40:
            continue
        seen.add(tuple(sel))
        c = fit(Wt, Zt[:, sel])
        lt, lv = left(Wt, Zt[:, sel], c), left(Wv, Zv[:, sel], c)
        p = len(sel) + n_consts(terms, sel)
        if p not in best or lv < best[p][0]:
            best[p] = (lv, lt, sel, c)
    last = np.inf
    for p in sorted(best):
        lv, lt, sel, c = best[p]
        if lv < last:
            last = lv
            print(f"  {len(sel):10d}  {p:10d}  {lt:12.4%}  {lv:10.4%}")
    for p in sorted(best):
        if len(best[p][2]) in (5, 10):
            lv, lt, sel, c = best[p]
            print(f"  support of {len(sel)} terms ({p} parameters), val {lv:.4%}:")
            for j, a in zip(sel, c):
                print(f"    {a:+9.4f}  {label(terms[j])}")
