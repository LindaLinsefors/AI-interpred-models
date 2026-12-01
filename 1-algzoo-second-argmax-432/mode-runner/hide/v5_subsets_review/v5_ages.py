"""Exact one-sample tests of the fresh states of runner_subsets.resample (one per natural state), for every subset q.

In the population, for a state with step t:
  P(t) = 1/8;   P(below | t) = (t-1)/(t+1),  P(new runner-up | t) = P(new maximum | t) = 1/(t+1);
  the ages (a_M, a_S) of M_{t-1} and S_{t-1} are uniform on the t (t-1) ordered pairs of different ages in 1..t,
  whatever the case.
Fresh states made from natural states must have the same law.  Chi-square tests against these exact probabilities:
  "t, case": 24 cells;   "ages given t and case": within each of the 24 cells, t (t-1) age pairs (696 degrees of freedom).

Run:  python -B v5_ages.py [normal|uniform] > v5_ages_<dist>.txt
"""
import sys
from itertools import combinations

import numpy as np
from scipy.stats import chi2

from v5_lib import KEYS, natural, rs, values

DIST = "uniform" if "uniform" in sys.argv else "normal"
TT = np.arange(2, 10)
P_TC = np.stack([(TT - 1) / (TT + 1), 1 / (TT + 1), 1 / (TT + 1)], 1) / 8          # (t, case)


def counts(f, seed, n=1_000_000, reps=4):
    """Counts of (t, case, a_M, a_S) among reps * n fresh states."""
    rng, c = np.random.default_rng(seed), np.zeros((8, 3, 10, 10))
    for _ in range(reps):
        _, s = natural(rng, n, dist=DIST)
        X, t = rs.resample(rng, s, 1, f, DIST)
        v = values(X[:, 0], t[:, 0], ages=True)
        np.add.at(c, (v["t"] - 2, v["case"], v["aMp"], v["aSp"]), 1)
    return c


print(f"######## inputs iid {DIST}; 4,000,000 fresh states per subset (one per natural state) ########")
print("| fixed | chi2 (23 d.o.f.) for t, case | p | chi2 (696 d.o.f.) for the ages given t and case | p | fresh states with an impossible pair of ages |")
print("|---|---|---|---|---|---|")
ps = []
for i, f in enumerate(fx for k in (4, 3, 2, 1) for fx in combinations(KEYS, k)):
    c = counts(f, 500 + i)
    tc = c.sum((2, 3)); e = P_TC * c.sum()
    x1 = ((tc - e) ** 2 / e).sum()
    x2, bad = 0.0, 0.0
    for j, t in enumerate(TT):
        ok = np.zeros((10, 10), bool); ok[1:t + 1, 1:t + 1] = ~np.eye(t, dtype=bool)
        bad += c[j][:, ~ok].sum()
        e2 = tc[j][:, None] / (t * (t - 1))
        x2 += ((c[j][:, ok] - e2) ** 2 / e2).sum()
    p1, p2 = chi2.sf(x1, 23), chi2.sf(x2, 696); ps += [p1, p2]
    print(f"| {', '.join(rs.NAME[k] for k in f)} | {x1:.1f} | {p1:.3f} | {x2:.1f} | {p2:.3f} | {int(bad)} |", flush=True)
ps = np.array(ps)
print(f"{len(ps)} p-values: smallest {ps.min():.4f} (Bonferroni: {min(1, ps.min() * len(ps)):.3f}), {np.sum(ps < 0.05)} below 0.05 (expected {0.05 * len(ps):.1f})")
