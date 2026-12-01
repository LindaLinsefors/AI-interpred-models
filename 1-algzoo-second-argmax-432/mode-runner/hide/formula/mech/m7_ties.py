"""The elimination ended with one sinusoid for all configurations and three steps of nearly equal size
(dA = 1.16, dB = 1.16, e1 = 1.17).  Tie them, and look at what the compact models miss."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, free, mse    # noqa: E402
from mgeneral import AF, BF, DG, E, MM, build             # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
BASE = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1")


def score(spec, label, show=False):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], s3)
    A, B = f(th)
    p = resolve(th)
    exc = {k: mse(s4, A, B, g) * s4["n"][g].sum() / s4["n"].sum() / VAR_Y for k, g in (("diag", DG), ("after", AF), ("before", BF))}
    print(f"{label:52s} {len(th):2d} par  validation {mse(s4, A, B) / VAR_Y:.3%}  (diag {exc['diag']:.2%}, after {exc['after']:.2%}, "
          f"before {exc['before']:.2%})")
    print("      " + ", ".join(f"{n} {p[n]:.4g}" for n in model["names"]))
    return A, B


score(dict(BASE, k=None), "9: shared sinusoid, dA, dB, e1, k")
score(dict(BASE, k=None, dB="dA"), "8: dB = dA")
score(dict(BASE, k=None, dB="dA", e1="dA"), "7: dB = e1 = dA")
score(dict(BASE, k=0.0, dB="dA", e1="dA"), "6: dB = e1 = dA, k = 0")
score(dict(BASE, k=0.0, dB="dA", e1=0.0), "5: dB = dA, no e1, k = 0")
score(dict(BASE, k=None, dB="dA", e1="dA", om=None), "8: 7 with omega free")
A, B = score(dict(BASE, k=None, dB="dA", e1="dA"), "7 again, for the residuals")

Af, Bf = free(s3)
for name, g in (("diag", DG), ("after", AF), ("before", BF)):
    for lab, T, Tf in (("A", A, Af), ("B", B, Bf)):
        if name == "diag" and lab == "B":
            continue
        print(f"\n{name}, {lab}: model minus free cells, rows m, columns e = 1..9")
        for mm in range(0, 9):
            row = [f"{(T - Tf)[g & (E == ee) & (MM == mm)][0]:6.2f}" if (g & (E == ee) & (MM == mm)).any() else "     ." for ee in range(1, 10)]
            if any(r.strip() != "." for r in row):
                print(f"   m={mm}: " + " ".join(row))
