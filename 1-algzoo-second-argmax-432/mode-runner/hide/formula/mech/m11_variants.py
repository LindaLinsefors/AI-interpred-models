"""Variants of the compact models: without the decay, 4-parameter versions, and stability of the fitted numbers
when the fit uses another seed (6) and the validation another seed (7)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mgeneral import AF, BF, DG, build              # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
s6, s7 = cell_stats(4_000_000, 6), cell_stats(2_000_000, 7)
PSI = 180 - 108.2 + 6.75
SHARED = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1", pd=PSI)


def score(spec, label, sf=s3, sv=s4):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], sf)
    A, B = f(th)
    p = resolve(th)
    exc = {k: mse(sv, A, B, g) * sv["n"][g].sum() / sv["n"].sum() / VAR_Y for k, g in (("diag", DG), ("after", AF), ("before", BF))}
    print(f"{label:60s} {len(th):2d} par  validation {mse(sv, A, B) / VAR_Y:.3%}  (diag {exc['diag']:.2%}, after {exc['after']:.2%}, "
          f"before {exc['before']:.2%})")
    print("      " + ", ".join(f"{n} {p[n]:.4g}" for n in model["names"]))


FIVE = dict(SHARED, dB="dA", e1="dA")
score(dict(SHARED, rA=1.0, rB=1.0, Gd=0.0, dA=0.0, dB=0.0, e1=0.0), "values only, no decay")
score(dict(SHARED, rA=1.0, rB=1.0, dA=0.0, dB=0.0, e1=0.0), "values + sinusoid, no decay (4)")
score(dict(SHARED, Gd=0.0, dB="dA", e1="dA"), "values + pulse step, no sinusoid (4)")
score(dict(FIVE, e1=0.0), "values + sinusoid + pulse step without e = 1 (5)")
score(dict(FIVE, rA=1.0, rB=1.0), "5, no decay")
score(dict(FIVE, rB=1.0), "5, decay on A only")
score(dict(FIVE, rA=1.0), "5, decay on S only")
score(FIVE, "5")
score(FIVE, "5, fit seed 6, validation seed 7", s6, s7)
score(dict(FIVE, k=None), "6")
score(dict(FIVE, k=None), "6, fit seed 6, validation seed 7", s6, s7)
NINE = dict(FIVE, k=None, bb=None, dB=None, pb=None)
score(NINE, "9")
score(NINE, "9, fit seed 6, validation seed 7", s6, s7)
