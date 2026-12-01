"""Shape of g(e) in the launch model: clock radius decay |lambda_clock|^(e-2), g(1) = g(2) instead of 1, a second
amplitude once neuron 5's write has arrived (m >= 2), and the k-term.  Fit seed 3, validation seed 4."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mgeneral import AF, BF, DG, build              # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
PSI = 180 - 108.2 + 6.75
RC = 0.9509
LAUNCH = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1", pd=PSI, dB="dA", e1=0.0, lon=1.0, launch=1.0, yd=1.0)


def score(spec, label):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], s3)
    A, B = f(th)
    p = resolve(th)
    exc = {k: mse(s4, A, B, g) * s4["n"][g].sum() / s4["n"].sum() / VAR_Y for k, g in (("diag", DG), ("after", AF), ("before", BF))}
    print(f"{label:64s} {len(th):2d} par  validation {mse(s4, A, B) / VAR_Y:.3%}  (diag {exc['diag']:.2%}, after {exc['after']:.2%}, "
          f"before {exc['before']:.2%})")
    print("      " + ", ".join(f"{n} {p[n]:.4g}" for n in model["names"]))


g2 = float(np.cos(np.radians(42.75 - PSI)))
score(LAUNCH, "5: launch, g(1) = 1")
score(dict(LAUNCH, launch=g2), f"5: g(1) = g(2) = {g2:.3f}")
score(dict(LAUNCH, rc=RC), "5: launch, radius decay 0.951^(e-2)")
score(dict(LAUNCH, rc=None), "6: launch, radius decay fitted")
score(dict(LAUNCH, Gold=None), "6: launch, own amplitude for m >= 2")
score(dict(LAUNCH, pd=None), "6: launch, phase fitted")
score(dict(LAUNCH, k=None, kz=1.0), "6: launch, k (e >= 2)")
score(dict(LAUNCH, k=None, kz=1.0, Gold=None), "7: launch, k, Gold")
score(dict(LAUNCH, k=None, kz=1.0, Gold=None, bb=None), "8: launch, k, Gold, bb")
score(dict(LAUNCH, k=None, kz=1.0, Gold=None, bb=None, pb=None), "9: launch, k, Gold, bb, pb")
score(dict(LAUNCH, k=None, kz=1.0, Gold=None, bb=None, pb=None, dB=None), "10: launch, k, Gold, bb, pb, dB")
