"""Greedy backward elimination over the general model (mgeneral.py): at each step apply the simplification
(fix a parameter at its mechanistic value, tie it to another, or switch a term off) that raises the validation
loss least.  Fit seed 3 (4M states), validation seed 4 (2M states)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mgeneral import build                          # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)


def score(spec):
    model, resolve = build(spec)
    f = lambda th: model["f"](dict(zip(model["names"], th)))
    th, _ = fit(f, model["start"], s3)
    A, B = f(th)
    return mse(s4, A, B) / VAR_Y, len(th), resolve(th)


MOVES = {"rA": [("rA", LAM)], "rB": [("rB", LAM)], "pa": [("pa", "pd")], "pb": [("pb", "pd"), ("pb", "pa")],
         "Ga": [("Ga", "Gd")], "Gb": [("Gb", "Gd"), ("Gb", "Ga")], "e1": [("e1", 0.0)], "kink": [("kink", 0.0)],
         "dA": [("dA", 0.0)], "dB": [("dB", 0.0)], "om": [("om", 42.75)], "e1b": [("e1b", 0.0), ("e1b", "e1")], "k": [("k", 0.0)]}

for start in ({"om": None, "e1b": None, "k": None}, {"om": None, "e1b": None, "k": None, "kink": None}, {}):
    spec = dict(start)
    v, n, p = score(spec)
    print(f"\nstart {sorted(start) or 'base'}: {n} parameters, validation {v:.3%}")
    print("    ", {k: round(float(x), 3) for k, x in p.items()})
    while True:
        trials = []
        for key, moves in MOVES.items():
            for name, val in moves:
                if name in spec and spec[name] is not None:
                    continue                                    # already simplified
                if name not in spec and name in ("om", "e1b", "k"):
                    continue                                    # fixed by default
                if isinstance(val, str) and spec.get(val) is not None and not isinstance(spec.get(val), type(None)):
                    continue                                    # tie target is itself fixed/tied
                trial = dict(spec, **{name: val})
                trials.append((score(trial), name, val, trial))
        if not trials:
            break
        (v2, n2, p2), name, val, trial = min(trials, key=lambda z: z[0][0])
        print(f"  {name} -> {val}: {n2} parameters, validation {v2:.3%}  (+{v2 - v:.3%})")
        print("      ", {k: round(float(x), 3) for k, x in p2.items() if k in [m for m in trial if trial[m] is None] or
                         k in ("a", "b", "ad", "Gd", "Ga", "Gb", "pd", "pa", "pb", "dA", "dB", "e1", "e1b", "k", "kink", "om", "rA", "rB")})
        spec, v = trial, v2
        if n2 <= 5:
            break
