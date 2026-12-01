"""Lens (c): what about the two arrival steps matters?  V = E[Var(y | four values, t, class of the ages)].

aM, aS = ages of M_{t-1} and S_{t-1}, counted back from t (1..t).  Run: python -B sc_ages.py > sc_ages.txt
"""
import numpy as np

from sc_lib import V_of, natural, y_of

rng = np.random.default_rng(11)
n, K = 150_000, 16
s = natural(rng, n)
y = y_of(s["X"])
nat = natural(rng, 2_000_000); var = y_of(nat["X"]).var()
print(f"Var(y) over 2,000,000 natural states: {var:.4f}; {n:,} groups of K = {K}")
CLS = {
    "four values (t free)":                         dict(fix_t=False),
    "four values, t":                               dict(),
    "+ aM":                                         dict(cls=lambda aM, aS, t: aM + 0 * aS),
    "+ aS":                                         dict(cls=lambda aM, aS, t: aS + 0 * aM),
    "+ aM and aS":                                  dict(cls=lambda aM, aS, t: 10 * aM + aS),
    "+ order only (is M' older than S')":           dict(cls=lambda aM, aS, t: (aM > aS).astype(int)),
    "+ aM - aS only":                               dict(cls=lambda aM, aS, t: aM - aS),
    "+ is aM = 1":                                  dict(cls=lambda aM, aS, t: (aM == 1) + 0 * aS),
    "+ min(aM, 2)  and min(aS, 2)":                 dict(cls=lambda aM, aS, t: 10 * np.minimum(aM, 2) + np.minimum(aS, 2)),
    "+ min(aM, 3)  and min(aS, 3)":                 dict(cls=lambda aM, aS, t: 10 * np.minimum(aM, 3) + np.minimum(aS, 3)),
    "+ min(aM, aS) (age of the younger)":           dict(cls=lambda aM, aS, t: np.minimum(aM, aS)),
    "+ max(aM, aS) (age of the older)":             dict(cls=lambda aM, aS, t: np.maximum(aM, aS)),
    "+ aM and order":                               dict(cls=lambda aM, aS, t: 10 * aM + (aM > aS)),
    "four values, aM and aS, t free":               dict(fix_t=False, cls=lambda aM, aS, t: 10 * aM + aS + 0 * t),
    "four values, aM, t free":                      dict(fix_t=False, cls=lambda aM, aS, t: aM + 0 * aS + 0 * t),
}
print("\n| fixed | V | s.e. | V / Var(y) in % | V below | V new runner-up | V new maximum | check: group mean - own y (z) |")
print("|---|---|---|---|---|---|---|---|")
res = {}
for name, opts in CLS.items():
    m, v = res[name] = V_of(rng, s, K, **opts)
    dz = (m - y); z = dz.mean() / (dz.std() / np.sqrt(n))
    print(f"| {name} | {v.mean():.4f} | {v.std() / np.sqrt(n):.4f} | {100 * v.mean() / var:.2f} | "
          + " | ".join(f"{v[s['case'] == c].mean():.3f}" for c in range(3)) + f" | {z:+.2f} |", flush=True)

base = res["four values, t"][1]
print("\nremoved from V(four values, t), in points of Var(y), with paired s.e.:")
for name in CLS:
    if name.startswith("+"):
        dv = base - res[name][1]
        print(f"  {name:42s} {100 * dv.mean() / var:6.2f} +- {100 * dv.std() / np.sqrt(n) / var:.2f}")

print("\nby step t (V in units of Var(y at that t) is not used; plain V):")
print("| t | four, t | + aM | + aS | + both | + order only | + aM - aS only | + is aM = 1 |")
print("|---|---|---|---|---|---|---|---|")
for t in range(2, 10):
    g = s["t"] == t
    print(f"| {t} | " + " | ".join(f"{res[k][1][g].mean():.3f}" for k in ("four values, t", "+ aM", "+ aS", "+ aM and aS",
          "+ order only (is M' older than S')", "+ aM - aS only", "+ is aM = 1")) + " |")
