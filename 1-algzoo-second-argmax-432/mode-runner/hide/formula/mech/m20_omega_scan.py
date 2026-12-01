"""Which frequency fits best?  Scan omega in the mech6 form (phase refitted at each omega), with and without the
pulse-timing terms (the step d and the bump at e = 1).  Fit seed 3, validation seed 4."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mgeneral import build                          # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
SIX = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1", dB="dA", e1="dA", k=None, pd=None)
NOPULSE = dict(SIX, dA=0.0, dB=0.0, e1=0.0, rA=1.0, rB=1.0)


def score(spec):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], s3)
    p = resolve(th)
    return mse(s4, *f(th)) / VAR_Y, p["pd"]


print("omega (deg) | mech6 form: validation, fitted psi | without the pulse terms and the decay: validation, psi")
for om in (30, 34, 36, 38, 40, 42.75, 45, 48, 52):
    (v1, p1), (v2, p2) = score(dict(SIX, om=om)), score(dict(NOPULSE, om=om))
    print(f"  {om:6.2f}    | {v1:.3%}, {p1:6.1f}  (peak at e = {1 + p1 / om:.2f})   | {v2:.3%}, {p2:6.1f}")
(v, p), = [score(dict(SIX, om=None))]
model, resolve = build(dict(SIX, om=None))
f = lambda th: model["f"](dict(zip(model["names"], th)))
th, _ = fit(f, model["start"], s3)
print(f"omega fitted: {resolve(th)['om']:.2f} deg, validation {v:.3%}")
