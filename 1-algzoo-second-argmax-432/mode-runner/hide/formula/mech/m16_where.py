"""Where does the 6-parameter model lose against the free cells?  Excess validation MSE (seed 4) per cell, summed by
(configuration, m) and by (configuration, e), in points of Var(y)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, free, sse    # noqa: E402
from mgeneral import AF, BF, DG, E, MM, build              # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
PSI = 180 - 108.2 + 6.75
SIX = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1", pd=PSI, dB="dA", e1="dA", k=None)
model, resolve = build(SIX)
f = lambda th: model["f"](dict(zip(model["names"], th)))
th, _ = fit(f, model["start"], s3)
A, B = f(th)
Af, Bf = free(s3)
Bf = np.where(DG, 0, Bf)
ok = s4["n"] > 0
exc = np.where(ok, sse(s4, A, B) - sse(s4, Af, Bf), 0) / s4["n"].sum() / VAR_Y * 100      # points
print(f"total excess over the free cells: {exc.sum():.3f} points")
for name, g in (("diag", DG), ("after", AF), ("before", BF)):
    print(f"\n{name}: excess by m (points): " + "  ".join(f"m={m}: {exc[g & (MM == m)].sum():.3f}" for m in range(9) if (g & (MM == m)).any()))
    print(f"{name}: excess by e (points): " + "  ".join(f"e={e}: {exc[g & (E == e)].sum():.3f}" for e in range(1, 10) if (g & (E == e)).any()))
