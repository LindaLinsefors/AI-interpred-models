"""Step 2: selection with one frequency omega and one decay rate rho per run, so that the parameter count is honest.

Dictionary per run: value factor (Mp+, S+, Mp, S, 1) x mask (17 configuration / young masks of lib.MASKS) x shape
(1, cos and sin of k omega e for k = 1, 2, 3, rho^m, rho^m cos(omega e), rho^m sin(omega e)).
Greedy forward selection on the training statistics, then a swap search at every size; scored on validation.
Parameters = amplitudes + omega (unless 42.75 deg, the main clock) + rho (if used, unless 0.9735, the runner mode).

Run:  python -B select_focus.py > select_focus.txt     (about 8 minutes)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import MASKS17, W42, columns, dictionary, fit, forward, label, left, load, n_consts, swap_refine     # noqa: E402

Wt, Wv = load("train"), load("val")
OMEGAS = (36, 38, 40, 41, 42, 42.75, 43.5, 44, 45, 46, 48, 50)
RHOS = (0.95, 0.96, 0.97, 0.9735, 0.98, 0.99)
KMAX, KSWAP = 30, 22
runs = {}
for om in OMEGAS:
    for rho in RHOS:
        terms = dictionary((om,), (rho,), masks=MASKS17, extra=False, aMp_decay=False)
        Zt = columns(Wt, [(t["value"], t["g"]) for t in terms])
        Zv = columns(Wv, [(t["value"], t["g"]) for t in terms])
        path = forward(Wt, Wv, terms, KMAX, Zt, Zv, verbose=False)
        res = {}
        for sel, c, lt, lv in path:
            k = len(sel)
            if k <= KSWAP:
                sel = swap_refine(Wt, Zt, sel)
                c = fit(Wt, Zt[:, sel]); lt, lv = left(Wt, Zt[:, sel], c), left(Wv, Zv[:, sel], c)
            res[k] = (sel, c, lt, lv, k + n_consts(terms, sel))
        runs[(om, rho)] = (terms, res)
        print(f"omega {om:5.2f} rho {rho:.4f}: val left at 4, 6, 8, 10, 12, 15, 20, 25, 30 amplitudes: "
              + "  ".join(f"{res[k][3]:.3%}" for k in (4, 6, 8, 10, 12, 15, 20, 25, 30) if k in res), flush=True)

# Pareto front over all runs: best validation score for each total number of parameters
best = {}
for key, (terms, res) in runs.items():
    for k, (sel, c, lt, lv, p) in res.items():
        if p not in best or lv < best[p][0]:
            best[p] = (lv, key, k)
print("\nPareto front (total parameters: best validation variance left, its omega, rho, amplitudes)")
front, last = [], np.inf
for p in sorted(best):
    lv, key, k = best[p]
    if lv < last:
        front.append(p); last = lv
        print(f"  {p:3d}: {lv:.4%}   omega {key[0]}, rho {key[1]}, {k} amplitudes")

print("\nnetwork constants only (omega = 42.75 deg, rho = 0.9735): amplitudes = parameters")
terms, res = runs[(W42, 0.9735)]
for k in sorted(res):
    print(f"  {k:3d}: train {res[k][2]:.4%}  val {res[k][3]:.4%}")

for p in front:
    lv, key, k = best[p]
    if p > 26:
        break
    terms, res = runs[key]
    sel, c = res[k][0], res[k][1]
    print(f"\nfront model with {p} parameters (omega {key[0]}, rho {key[1]}): val {lv:.4%}")
    for j, a in sorted(zip(sel, c), key=lambda z: (terms[z[0]]["mask"], terms[z[0]]["value"])):
        print(f"  {a:+9.4f}  {label(terms[j])}")
