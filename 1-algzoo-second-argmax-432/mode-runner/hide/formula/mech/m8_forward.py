"""Greedy forward selection from the 7-parameter model (one sinusoid, one pulse step): at each step free the
parameter (or untie it) that lowers the validation loss most.  Fit seed 3, validation seed 4."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mgeneral import build                          # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
SEVEN = dict(rA=LAM, rB=LAM, kink=0.0, pa="pd", pb="pd", Ga="Gd", Gb="Gd", e1b="e1", dB="dA", e1="dA", k=None)
CANDIDATES = ["bb", "ab", "Gb", "pb", "Ga", "pa", "e1", "dB", "e1b", "rA", "rB", "om", "kink", "sA", "e1d"]


def score(spec):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], s3)
    A, B = f(th)
    return mse(s4, A, B) / VAR_Y, len(th), resolve(th)


spec = dict(SEVEN)
v, n, p = score(spec)
print(f"start: {n} parameters, validation {v:.3%}")
while n < 16:
    trials = []
    for c in CANDIDATES:
        if spec.get(c, "absent") is None:
            continue                                         # already free
        trial = dict(spec, **{c: None})
        trials.append((score(trial), c, trial))
    (v2, n2, p2), c, trial = min(trials, key=lambda z: z[0][0])
    print(f"  free {c}: {n2} parameters, validation {v2:.3%}  ({v2 - v:+.3%})")
    print("      " + ", ".join(f"{k} {p2[k]:.4g}" for k in trial if trial[k] is None or k in ("a", "b", "ad", "Gd", "pd", "dA")))
    spec, v, n = trial, v2, n2
