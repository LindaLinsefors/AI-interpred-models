"""Replicate of v5_ages.py for the two smallest p-values there (uniform inputs: ages for {S_(t-1), S_t}, p = 0.0012;
t and case for {M_t}, p = 0.007), with fresh seeds and four times as many fresh states (16,000,000 per subset and seed).

Run:  python -B v5_ages_rep.py uniform > v5_ages_rep.txt
"""
import numpy as np
from scipy.stats import chi2

import v5_ages as a      # with "uniform" on the command line; prints its own table first

print("\n######## replicate: 16,000,000 fresh states per row ########")
print("| fixed | seed | chi2 (23 d.o.f.) for t, case | p | chi2 (696 d.o.f.) for the ages given t and case | p |")
print("|---|---|---|---|---|---|")
for f in (("Sp", "S"), ("M",)):
    for seed in (900, 901):
        c = a.counts(f, seed, reps=16)
        tc = c.sum((2, 3)); e = a.P_TC * c.sum()
        x1, x2 = ((tc - e) ** 2 / e).sum(), 0.0
        for j, t in enumerate(a.TT):
            ok = np.zeros((10, 10), bool); ok[1:t + 1, 1:t + 1] = ~np.eye(t, dtype=bool)
            e2 = tc[j][:, None] / (t * (t - 1))
            x2 += ((c[j][:, ok] - e2) ** 2 / e2).sum()
        print(f"| {', '.join(a.rs.NAME[k] for k in f)} | {seed} | {x1:.1f} | {chi2.sf(x1, 23):.3f} | {x2:.1f} | {chi2.sf(x2, 696):.3f} |", flush=True)
