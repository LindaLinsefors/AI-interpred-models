"""Exploration: the free tables A(e), B(e) per group, then compact models with one shared phase function
g(e) = cos(omega (e - e0)).  Groups: diag (x_t new maximum), after/before with m >= 2, after m = 0, after m = 1,
before m = 1.  For m >= 2, B is multiplied by rho^(m - 2).  Shape parameters (omega, e0, rho) by grid search on
the training states; amplitudes by least squares.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata import bench, data, lack, report     # noqa: E402

P = lambda a: np.maximum(a, 0)
d, b = data(2_000_000, 1), bench()
np.set_printoptions(precision=2, suppress=True, linewidth=200)


def prep(q):
    diag, after, before = q["aS"] == q["aMp"], q["aS"] < q["aMp"], q["aS"] > q["aMp"]
    m = np.minimum(q["aS"], q["aMp"])
    return dict(Mp=P(q["Mp"]), S=P(q["S"]), e=np.where(diag, q["aMp"], np.abs(q["aS"] - q["aMp"])).astype(float), m=m,
                groups={"diag": diag, "after, m >= 2": after & (m >= 2), "before, m >= 2": before & (m >= 2),
                        "after, m = 0": after & (m == 0), "after, m = 1": after & (m == 1), "before, m = 1": before & (m == 1)})


D, B_ = prep(d), prep(b)

# ---- 1. free tables (one value per e and group), rho = 0.97
print("free tables, rho = 0.97: coefficient of Mp+ (A) and of S+ (B) by e = 1..9")
for name, g in D["groups"].items():
    A, Bt = np.full(10, np.nan), np.full(10, np.nan)
    dec = np.where(D["m"] >= 2, 0.97 ** (D["m"] - 2.0), 1.0)
    for e in range(1, 10):
        k = g & (D["e"] == e)
        if k.sum() < 300:
            continue
        cols = [D["Mp"][k]] + ([] if name == "diag" else [D["S"][k] * dec[k]])
        c = np.linalg.lstsq(np.column_stack(cols), d["y"][k], rcond=None)[0]
        A[e], Bt[e] = c[0], (c[1] if name != "diag" else np.nan)
    print(f"  {name:16s} A: {A[1:]}")
    if name != "diag":
        print(f"  {'':16s} B: {Bt[1:]}")


# ---- 2. compact models
def design(Q, omega, e0, rho, spec):
    """spec: dict group -> (basis of A, basis of B), basis in {'0': absent, '1': constant, 'g': 1 and g(e)}."""
    g_e = np.cos(np.radians(omega) * (Q["e"] - e0))
    dec = np.where(Q["m"] >= 2, rho ** (Q["m"] - 2.0), 1.0)
    cols = []
    for grp, (ba, bb) in spec.items():
        mask = np.zeros(len(Q["e"]), bool)
        for gname in grp.split("+"):
            mask |= Q["groups"][gname]
        for val, bas, extra in ((Q["Mp"], ba, 1.0), (Q["S"], bb, dec)):
            if bas in ("1", "g"):
                cols.append(val * extra * mask)
            if bas == "g":
                cols.append(val * extra * g_e * mask)
    return np.column_stack(cols)


def fit(spec, omegas=(42.75,), e0s=np.arange(1.0, 5.01, 0.25), rhos=(0.96, 0.97, 0.98)):
    best = None
    sub = slice(0, 600_000)                                   # grid search on a subsample, final fit on all
    Dsub = dict(D, Mp=D["Mp"][sub], S=D["S"][sub], e=D["e"][sub], m=D["m"][sub], groups={k: v[sub] for k, v in D["groups"].items()})
    for om, e0, rho in product(omegas, e0s, rhos):
        X = design(Dsub, om, e0, rho, spec)
        c, res, *_ = np.linalg.lstsq(X, d["y"][sub], rcond=None)
        r = res[0] if len(res) else np.sum((d["y"][sub] - X @ c) ** 2)
        if best is None or r < best[0]:
            best = (r, om, e0, rho)
    _, om, e0, rho = best
    c = np.linalg.lstsq(design(D, om, e0, rho, spec), d["y"], rcond=None)[0]
    f = design(B_, om, e0, rho, spec) @ c
    return f, c, (om, e0, rho)


specs = {
    "C1: shared main group, A const": {"diag": ("g", "0"), "after, m >= 2+before, m >= 2": ("1", "g"),
                                      "after, m = 0+after, m = 1": ("1", "g"), "before, m = 1": ("1", "g")},
    "C2: main split after/before": {"diag": ("g", "0"), "after, m >= 2": ("1", "g"), "before, m >= 2": ("1", "g"),
                                    "after, m = 0+after, m = 1": ("1", "g"), "before, m = 1": ("1", "g")},
    "C3: C2 with m = 0 and m = 1 separate": {"diag": ("g", "0"), "after, m >= 2": ("1", "g"), "before, m >= 2": ("1", "g"),
                                             "after, m = 0": ("1", "g"), "after, m = 1": ("1", "g"), "before, m = 1": ("1", "g")},
    "C4: C3 with A = 1 + g everywhere": {"diag": ("g", "0"), "after, m >= 2": ("g", "g"), "before, m >= 2": ("g", "g"),
                                         "after, m = 0": ("g", "g"), "after, m = 1": ("g", "g"), "before, m = 1": ("g", "g")},
}
print("\ncompact models (lack of fit against the best function of the four quantities; cell by cell 0.0358)")
for name, spec in specs.items():
    for omegas in ((42.75,), (36, 38, 40, 42.75, 45)):
        f, c, shape = fit(spec, omegas)
        L = lack(f, b)
        print(f"  {name:40s} omega {shape[0]:5.2f} e0 {shape[1]:4.2f} rho {shape[2]:.2f}: {len(c):2d} amplitudes, lack {L.mean():.4f}, "
              f"variance left {(b['v_ages'].mean() + L.mean()) / 16.475:.2%}")
f, c, shape = fit(specs["C3: C2 with m = 0 and m = 1 separate"])
report(f, b, f"C3 at omega {shape[0]}, e0 {shape[1]}, rho {shape[2]}; amplitudes {np.round(c, 3)}")
