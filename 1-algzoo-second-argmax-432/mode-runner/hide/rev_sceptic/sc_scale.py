"""Lens (a): the scale-free version of the variance left, r = y / M_t, on states with a positive S_{t-1}.

Var(r | q) = Var(y | q) / M_t^2 whenever q contains the four values.  Run: python -B sc_scale.py > sc_scale.txt
"""
import numpy as np

from sc_lib import V_of, natural, y_of

rng = np.random.default_rng(31)
nat = natural(rng, 4_000_000); y = y_of(nat["X"])
n, K = 150_000, 16
s = {key: a[:n] for key, a in nat.items()}
res = {"four values": V_of(rng, s, K, fix_t=False)[1],
       "four values, t": V_of(rng, s, K)[1],
       "four values, t, both ages": V_of(rng, s, K, cls=lambda aM, aS, t: 10 * aM + aS)[1]}
print("| population | fixed | Var(y) | V | left | mean of r | Var(r) | E[Var(r | fixed)] | s.e. | left, scale-free | sd(r | fixed) / mean r |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for cut in (0.0, 0.2, 0.5):
    a, g = nat["Sp"] > cut, s["Sp"] > cut
    r = y[a] / nat["M"][a]
    for name, v in res.items():
        e = v[g] / s["M"][g] ** 2
        print(f"| S_(t-1) > {cut} | {name} | {y[a].var():.3f} | {v[g].mean():.3f} | {100 * v[g].mean() / y[a].var():.1f}% | {r.mean():.3f} | {r.var():.4f} "
              f"| {e.mean():.4f} | {e.std() / np.sqrt(g.sum()):.4f} | {100 * e.mean() / r.var():.1f}% | {np.sqrt(e.mean()) / r.mean():.3f} |")
a = nat["Sp"] > 0
r = y[a] / nat["M"][a]
print(f"\nS_(t-1) > 0: sd(r) / mean(r) = {r.std() / r.mean():.3f};  quantiles of r at 1, 25, 50, 75, 99%: {np.round(np.quantile(r, [.01, .25, .5, .75, .99]), 2)}")
h1, h2 = r[: len(r) // 2], r[len(r) // 2:]
print(f"Var(r) in two halves of the sample: {h1.var():.4f}, {h2.var():.4f}")
