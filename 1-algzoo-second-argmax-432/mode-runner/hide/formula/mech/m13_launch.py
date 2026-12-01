"""The e = 1 bump explained (m12): at e = 1 the comparator thresholds are set by neuron 4's pulse (the launch), and
the write is near the peak of the sinusoid, not at its value for phase 0.  And the diagonal at e = 1 lacks the old
maximum's neuron-5 write (n5 1.18 against 2.8) and the clip of neuron 0 (-0.19 against -0.6): the pulse step.
Model: g(1) = 1 (launch at the peak) in every configuration, the pulse step on aMp = 1 everywhere, no e1 parameter."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mgeneral import AF, BF, DG, build              # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
PSI = 180 - 108.2 + 6.75
SHARED = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1", pd=PSI)
LAUNCH = dict(SHARED, dB="dA", e1=0.0, lon=1.0, launch=1.0, yd=1.0)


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


score(dict(SHARED, dB="dA", e1="dA"), "5: e = 1 bump tied to the pulse step (as before)")
score(LAUNCH, "5: launch at the peak, pulse step also on the diagonal")
score(dict(LAUNCH, yd=0.0), "5: launch at the peak, diagonal without the pulse step")
score(dict(LAUNCH, launch=None), "6: launch value fitted")
score(dict(SHARED, dB="dA", e1="dA", k=None), "6: e = 1 bump tied to the pulse step, + k")
score(dict(LAUNCH, k=None), "6: launch at the peak, + k")
score(dict(LAUNCH, k=None, launch=None), "7: launch value fitted, + k")
score(dict(LAUNCH, k=None, bb=None), "7: launch at the peak, k, own b for 'before'")
score(dict(LAUNCH, k=None, bb=None, dB=None, pb=None), "9: launch at the peak, k, bb, dB, pb")
score(dict(LAUNCH, k=None, bb=None, dB=None, pb=None, launch=None), "10: ... launch value fitted")
score(dict(SHARED, dB=None, e1="dA", k=None, bb=None, pb=None), "9: e = 1 bump tied to dA, k, bb, dB, pb")
score(dict(LAUNCH, k=None, kz=1.0), "6: launch at the peak, + k for e >= 2 only")
score(dict(LAUNCH, k=None, kz=1.0, bb=None), "7: ... + own b for 'before'")
score(dict(LAUNCH, k=None, kz=1.0, bb=None, dB=None, pb=None), "9: ... + dB, pb")
score(dict(LAUNCH, k=None, kz=1.0, bb=None, dB=None, pb=None, launch=None), "10: ... launch value fitted")
