"""Number 7 from natural samples: the median over states with S_{t-1} > 0 of  sd(y | G4) / |E[y | G4]|.
python -B number7_local.py

sd(y | G4) and E[y | G4] at the G4 of a state are estimated from its K nearest states of the same case (nearest in the
free coordinates of G4, any step t): a straight-line fit of y on the free coordinates among those K states gives
E[y | G4] (its value at the state) and sd(y | G4) (its residual sd). K is varied to show what the choice does:
a small K gives a noisy sd for each state (and y given G4 has heavy tails), a large K a wide neighbourhood.
"""
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from states import CASES, FREE, case_of, sample_states

sys.dont_write_bytecode = True
N, QUERIES, KS, CHUNK = 16_000_000, 40_000, [32, 128, 512, 2048, 8192], 1_000
T0 = time.time()
t, G4, y = sample_states(N, seed=20261125)                # the states of nn_estimator.py
case = case_of(G4)
rng = np.random.default_rng(7)
query = np.sort(rng.choice(np.flatnonzero(G4[:, 1] > 0), QUERIES, replace=False))   # random states with S_{t-1} > 0
mean, sd, radius = (np.empty((len(KS), QUERIES)) for _ in range(3))

for c in range(3):
    idx = np.flatnonzero(case == c)
    X, yc = G4[idx][:, FREE[c]], y[idx]
    tree = cKDTree(X)
    rows = np.flatnonzero(case[query] == c)               # positions in `query` of the queries of this case
    for a in range(0, len(rows), CHUNK):
        r = rows[a:a + CHUNK]
        Xq = G4[query[r]][:, FREE[c]]
        dist, j = tree.query(Xq, k=max(KS), workers=-1)   # the state itself is the first of its neighbours
        for i, K in enumerate(KS):
            D = np.concatenate([np.ones((len(r), K, 1)), X[j[:, :K]] - Xq[:, None, :]], axis=2)     # (queries, K, 1 + dim)
            Y = yc[j[:, :K]]
            beta = np.linalg.solve(np.einsum("qka,qkb->qab", D, D), np.einsum("qka,qk->qa", D, Y)[..., None])[..., 0]
            res = Y - np.einsum("qka,qa->qk", D, beta)
            mean[i, r], sd[i, r], radius[i, r] = beta[:, 0], np.sqrt((res ** 2).sum(1) / (K - D.shape[2])), dist[:, K - 1]
    print(f"{CASES[c]}: {len(rows):,} queries done ({time.time() - T0:.0f} s)", flush=True)


def median_se(z, groups=40):
    """Median, and its standard error from the medians of 40 random groups of the queries."""
    med = [np.median(g) for g in np.array_split(z[rng.permutation(len(z))], groups)]
    return np.median(z), np.std(med, ddof=1) / np.sqrt(groups)


ratio = sd / np.abs(mean)
qc = case[query]
print(f"\n{QUERIES:,} random states with S_{{t-1}} > 0 out of {N:,}; shares of the cases among them: "
      + ", ".join(f"{CASES[c]} {np.mean(qc == c):.4f}" for c in range(3)))
print("\nmedian of sd(y | G4) / |E[y | G4]| over states with S_{t-1} > 0, by the number K of neighbours")
print(f"{'K':>5}{'median':>10}{'se':>9}{'quartiles':>20}" + "".join(f"{c:>16}" for c in CASES)
      + f"{'median sd':>12}{'median |mean|':>15}{'median radius: below, other':>30}")
for i, K in enumerate(KS):
    med, se = median_se(ratio[i])
    q1, q3 = np.percentile(ratio[i], [25, 75])
    print(f"{K:>5}{med:10.4f}{se:9.4f}{q1:11.4f}{q3:9.4f}" + "".join(f"{np.median(ratio[i][qc == c]):16.4f}" for c in range(3))
          + f"{np.median(sd[i]):12.4f}{np.median(np.abs(mean[i])):15.4f}"
          + f"{np.median(radius[i][qc == 0]):18.4f}{np.median(radius[i][qc != 0]):12.4f}")
print("\nfor comparison, from pooled moments of the same queries: "
      f"sqrt(mean of sd^2) / mean |E[y | G4]| = {np.sqrt(np.mean(sd[-1] ** 2)) / np.mean(np.abs(mean[-1])):.4f}  (K = {KS[-1]})")
print(f"mean of sd^2 over the queries, K = {KS}: " + ", ".join(f"{np.mean(s ** 2):.4f}" for s in sd)
      + "   (compare E[Var(y | G4) | S_{t-1} > 0] in nn_estimator.txt)")
print(f"total time {time.time() - T0:.0f} s")
