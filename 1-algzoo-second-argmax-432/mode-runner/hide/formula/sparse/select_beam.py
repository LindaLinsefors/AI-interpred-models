"""Step 3: beam search (width 40) instead of greedy selection, with the masks aMp = 1 / aMp >= 2 (neuron 4's pulse
alone / all pulses entered) and the decay rho^aMp added to the dictionary of select_focus.py.
One frequency omega and one decay rate rho per run.  Fit on train, score on val (variance left = MSE / 16.475).
Parameters = amplitudes + omega (unless 42.75 deg) + rho (if used, unless 0.9735).

Run:  python -B select_beam.py > select_beam.txt
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import beam, columns, dictionary, fit, label, left, load, n_consts     # noqa: E402

Wt, Wv = load("train"), load("val")
OMEGAS, RHOS, KMAX = (38, 40, 41, 42.75), (0.96, 0.9735, 0.98), 24
runs = {}
for om in OMEGAS:
    for rho in RHOS:
        t0 = time.time()
        terms = dictionary((om,), (rho,), extra=False)
        Zt = columns(Wt, [(t["value"], t["g"]) for t in terms])
        Zv = columns(Wv, [(t["value"], t["g"]) for t in terms])
        res = {}
        for k, sel in beam(Wt, Zt, KMAX).items():
            c = fit(Wt, Zt[:, sel])
            res[k] = (sel, c, left(Wt, Zt[:, sel], c), left(Wv, Zv[:, sel], c), k + n_consts(terms, sel))
        runs[(om, rho)] = (terms, res)
        print(f"omega {om:5.2f} rho {rho:.4f} ({len(terms)} terms, {time.time() - t0:.0f} s): val left at k = 3..24: "
              + " ".join(f"{res[k][3] * 100:.3f}" for k in range(3, KMAX + 1)), flush=True)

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
for p in front:
    lv, key, k = best[p]
    terms, res = runs[key]
    sel, c = res[k][0], res[k][1]
    print(f"\nfront model with {p} parameters (omega {key[0]}, rho {key[1]}): train {res[k][2]:.4%}, val {lv:.4%}")
    for j, a in sorted(zip(sel, c), key=lambda z: (terms[z[0]]["mask"], terms[z[0]]["value"])):
        print(f"  {a:+9.4f}  {label(terms[j])}")
