"""Compact end of the front.  The phase of the sinusoid is fixed from the weights (m9: psi = 180 - arg kappa_C = 71.8
deg in the free-evolved clock phase, + 6.75 deg for the clock's 36 deg first step = 78.5 deg in the variable
42.75 (e - 1)); decay lambda = 0.9735 and omega = 42.75 deg are eigenvalues.  Fit seed 3, validation seed 4."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mgeneral import AF, BF, DG, build              # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
PSI = 180 - 108.2 + 6.75
SHARED = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1")


def score(spec, label):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], s3)
    A, B = f(th)
    p = resolve(th)
    exc = {k: mse(s4, A, B, g) * s4["n"][g].sum() / s4["n"].sum() / VAR_Y for k, g in (("diag", DG), ("after", AF), ("before", BF))}
    print(f"{label:60s} {len(th):2d} par  validation {mse(s4, A, B) / VAR_Y:.3%}  (diag {exc['diag']:.2%}, after {exc['after']:.2%}, "
          f"before {exc['before']:.2%})")
    print("      " + ", ".join(f"{n} {p[n]:.4g}" for n in model["names"]))


NODEC = dict(rA=1.0, rB=1.0)                          # without the pulse steps the decay from m = 2 makes no sense
score(dict(SHARED, Gd=0.0, pd=0.0, dA=0.0, dB=0.0, e1=0.0, **NODEC), "values only (a, b, ad)")
score(dict(SHARED, dA=0.0, dB=0.0, e1=0.0, pd=PSI, **NODEC), "+ sinusoid, phase from the weights (G)")
score(dict(SHARED, dA=0.0, dB=0.0, e1=0.0, **NODEC), "+ sinusoid, phase fitted (G, psi)")
score(dict(SHARED, dB="dA", e1=0.0, pd=PSI), "+ pulse step on aMp = 1 and aS <= 1 (delta)")
score(dict(SHARED, dB="dA", e1="dA", pd=PSI), "+ the same step at e = 1")
score(dict(SHARED, dB="dA", e1="dA", pd=None), "   ... phase fitted")
score(dict(SHARED, dB="dA", e1="dA", pd=PSI, k=None), "+ k (after: sinusoid times S - k Mp)")
score(dict(SHARED, dB="dA", e1="dA", pd=None, k=None), "   ... phase fitted")
score(dict(SHARED, dB="dA", e1="dA", pd=PSI, k=None, bb=None), "+ own b for 'before'")
score(dict(SHARED, dB=None, e1="dA", pd=PSI, k=None, bb=None), "+ own dB")
score(dict(SHARED, dB=None, e1="dA", pd=PSI, k=None, bb=None, pb=None), "+ own phase for 'before'")
score(dict(SHARED, dB=None, e1="dA", pd=None, k=None, bb=None, pb=None), "   ... phase of the others fitted too")
