"""Replicates of estimator (a): the last column of nn_estimator.py (16 million states, one neighbour search over all
of them) for four independent samples, the first being the sample of nn_estimator.py.      python -B nn_replicates.py

The spread between the replicates checks the standard errors of nn_estimator.py, which come from blocks of one
sample, and the mean over the replicates is a more precise estimate (64 million states).
"""
import sys
import time

import numpy as np

from states import CASES, case_of, group_means, mean_se, neighbours, sample_states

sys.dont_write_bytecode = True
N, SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 16_000_000, [20261125, 1, 2, 3]     # a smaller N: testing only
T0 = time.time()
table = []                                                # [replicate][row] = (estimate, se from 64 groups, Var y, share)
for seed in SEEDS:
    t, G4, y = sample_states(N, seed)
    case, everyone = case_of(G4), np.ones(N, bool)
    j = neighbours(G4, case, t, 1)[0]
    rows = ([("G4", "all states", everyone)] + [("G4", CASES[c], case == c) for c in range(3)]
            + [("G4", "S_{t-1} > 0", G4[:, 1] > 0)] + [("G4,t", f"t = {s}", t == s) for s in range(2, 10)]
            + [("G4,t", "all states", everyone), ("Mt,St", "all states", everyone)])
    e = {k: 0.5 * (y - y[j[k]]) ** 2 for k in j}
    table.append([(e[k][m].mean(), mean_se(group_means(e[k], m))[1], y[m].var(), m.mean()) for k, label, m in rows])
    print(f"seed {seed}: mean y {y.mean():.4f}, Var y {y.var():.4f}   ({time.time() - T0:.0f} s)", flush=True)
est, se_groups, var, share = np.array(table).transpose(2, 1, 0)        # each (rows, replicates)

R = len(SEEDS)
se_spread = est.std(1, ddof=1) / np.sqrt(R)
print(f"\n=== nearest-neighbour estimates of E[Var(y | condition) | subset]: {R} independent samples of {N:,} states ===")
print("se: sd of the replicates / sqrt(replicates). se*: the same se predicted from 64 groups of states inside each")
print("replicate; it is too small, because it ignores that a state and its neighbour (often each other's neighbour, with")
print("the same squared difference) fall into different groups. The estimates are not corrected for the bias column of")
print("nn_estimator.txt (same density, so the same bias).")
print(f"{'condition':<11}{'subset':<15}" + "".join(f"{'seed ' + str(s):>15}" for s in SEEDS)
      + f"{'mean':>10}{'se':>8}{'se*':>8}{'Var y':>10}{'mean / Var y':>14}{'share':>9}")
for r, (k, label, m) in enumerate(rows):
    print(f"{k:<11}{label:<15}" + "".join(f"{v:15.4f}" for v in est[r]) + f"{est[r].mean():10.4f}{se_spread[r]:8.4f}"
          f"{np.sqrt(np.mean(se_groups[r] ** 2) / R):8.4f}{var[r].mean():10.4f}{est[r].mean() / var[r].mean():14.5f}{share[r].mean():9.5f}")
print(f"\nratio se / se* over the rows: median {np.median(se_spread / np.sqrt(np.mean(se_groups ** 2, 1) / R)):.2f} "
      f"(an sd estimated from {R} replicates scatters by about +-{100 / np.sqrt(2 * (R - 1)):.0f}%)")
print(f"total time {time.time() - T0:.0f} s")
