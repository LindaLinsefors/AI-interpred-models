"""Step 6: the final search in the readable vocabulary, and the frequency of the selected structures.

Vocabulary as in select_clean.py (values Mp+, S+, 1; 12 masks), harmonics 1..3 of omega, rho = 0.9735 (the runner
mode's eigenvalue, not fitted).  Beam search of width 150, then a swap search at every size.  Then, for the best
structure at several sizes, omega is refitted continuously (the structure, i.e. the masks and shapes, held fixed)
by a scan on the training statistics, and the result scored on val.

Run:  python -B select_final.py > select_final.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib     # noqa: E402
from lib import A, beam, columns, dictionary, fit, label, left, load, n_consts, shapes, swap_refine, MASKS     # noqa: E402

MASKS["young"] = A["m"] <= 1
MASKS["after01"] = A["after"] & (A["m"] <= 1)
USE = ("all", "after", "before", "diag", "beforeD", "young", "after01", "before1", "m0", "m2", "Mp1", "Mp2")
VALUES, RHO, KMAX = ("Mp+", "S+", "1"), 0.9735, 20
Wt, Wv = load("train"), load("val")


def build(om):
    terms = dictionary((om,), (RHO,), masks=USE, values=VALUES, harmonics=(1, 2, 3), extra=False)
    return terms, columns(Wt, [(t["value"], t["g"]) for t in terms]), columns(Wv, [(t["value"], t["g"]) for t in terms])


def regrid(terms, sel, om):
    """The same structure (value, mask, shape name with the frequency replaced) at another frequency omega."""
    old = terms[sel[0]]["consts"]
    sh = shapes((om,), (RHO,), harmonics=(1, 2, 3), extra=False)
    out = []
    for j in sel:
        t = terms[j]
        name = t["shape"]
        for o in {c[1] for c in t["consts"] if c[0] == "w"}:
            name = name.replace(f"*{o}*", f"*{om}*").replace(f"({o}*", f"({om}*")
        out.append((t["value"], sh[name][0] * MASKS[t["mask"]]))
    return out


runs = {}
for om in (36, 38, 40, 42.75):
    terms, Zt, Zv = build(om)
    res = {}
    for k, sel in beam(Wt, Zt, KMAX, width=150).items():
        sel = swap_refine(Wt, Zt, sel)
        c = fit(Wt, Zt[:, sel])
        res[k] = (sel, c, left(Wt, Zt[:, sel], c), left(Wv, Zv[:, sel], c))
    runs[om] = (terms, res)
    print(f"omega {om:5.2f} ({len(terms)} terms): val left, k = 2..{KMAX}: " + " ".join(f"{res[k][3] * 100:.3f}" for k in range(2, KMAX + 1)), flush=True)

print("\nfront (parameters = amplitudes, + 1 for a fitted omega other than 42.75 deg):")
best = {}
for om, (terms, res) in runs.items():
    for k, r in res.items():
        p = k + (om != 42.75)
        if p not in best or r[3] < best[p][0]:
            best[p] = (r[3], om, k)
for p in sorted(best):
    print(f"  {p:3d}: val {best[p][0]:.4%}  (omega {best[p][1]}, {best[p][2]} amplitudes)")

print("\nomega refitted for fixed structures (structure found at omega = 42.75 deg):")
terms, res = runs[42.75]
grid = np.arange(30, 50.01, 0.5)
for k in (3, 4, 5, 6, 8, 10, 12, 16, 20):
    sel = res[k][0]
    tr = []
    for om in grid:
        T = regrid(terms, sel, om)
        Zt_, Zv_ = columns(Wt, T), columns(Wv, T)
        c = fit(Wt, Zt_)
        tr.append((left(Wt, Zt_, c), left(Wv, Zv_, c)))
    tr = np.array(tr)
    i = int(np.argmin(tr[:, 0]))
    print(f"  k = {k:2d}: at 42.75 deg val {res[k][3]:.4%};  best omega {grid[i]:.1f} deg: train {tr[i, 0]:.4%}, val {tr[i, 1]:.4%}"
          f";  val at 36, 38, 40, 45 deg: " + ", ".join(f"{tr[np.argmin(np.abs(grid - o)), 1]:.3%}" for o in (36, 38, 40, 45)))

for om in (42.75, 38):
    terms, res = runs[om]
    for k in (3, 5, 6, 8, 10, 12, 16, 20):
        sel, c, lt, lv = res[k]
        print(f"\nomega {om}, {k} amplitudes: train {lt:.4%}, val {lv:.4%}")
        for j, a in sorted(zip(sel, c), key=lambda z: (terms[z[0]]["value"], terms[z[0]]["mask"], terms[z[0]]["shape"])):
            print(f"    {a:+9.4f}  {label(terms[j])}")
