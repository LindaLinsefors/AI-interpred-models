"""Why does the e = 1 bump tied to the pulse step beat the launch rule once k is added (3.893% against 3.924%)?
Excess validation MSE per cell group for the two 6-parameter models, and hybrids."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, free, mse, sse    # noqa: E402
from mgeneral import AF, BF, DG, E, MM, build                   # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
PSI = 180 - 108.2 + 6.75
COMMON = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1", pd=PSI, dB="dA", k=None)
Af, Bf = free(s3)
Bf = np.where(DG, 0, Bf)
ok = s4["n"] > 0


def tabs(spec, label):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], s3)
    A, B = f(th)
    print(f"{label:58s} {len(th)} par  validation {mse(s4, A, B) / VAR_Y:.3%}   " + ", ".join(f"{n} {x:.3g}" for n, x in zip(model["names"], th)))
    return np.where(ok, sse(s4, A, B) - sse(s4, Af, Bf), 0) / s4["n"].sum() / VAR_Y * 100


x1 = tabs(dict(COMMON, e1="dA"), "e = 1 bump tied to the pulse step, k")
x2 = tabs(dict(COMMON, e1=0.0, lon=1.0, launch=1.0, yd=1.0, kz=1.0), "launch, pulse step on the diagonal, k (e >= 2)")
x3 = tabs(dict(COMMON, e1=0.0, lon=1.0, launch=1.0, yd=1.0, kz=0.0), "launch, pulse step on the diagonal, k (all e)")
tabs(dict(COMMON, e1="dA", e1d="dA", yd=1.0), "e = 1 bump on all three, pulse step on the diagonal, k")
print("\nexcess (points) by group: bump-tied | launch (k for e >= 2)")
for name, g in (("diag", DG), ("after", AF), ("before", BF)):
    for lab, sel in (("e = 1", E == 1), ("e >= 2, m <= 1", (E >= 2) & (MM <= 1)), ("e >= 2, m >= 2", (E >= 2) & (MM >= 2))):
        print(f"  {name:6s} {lab:15s} {x1[g & sel].sum():.4f} | {x2[g & sel].sum():.4f}")
