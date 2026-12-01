"""Number 7 by regression: the median over states with S_{t-1} > 0 of  sd(y | G4) / |E[y | G4]|.
python -B number7_regression.py

Both functions of G4 are fitted with gradient-boosted trees, on separate sets of states:
  mean      E[y | G4]    fitted to y on the states A
  variance  Var(y | G4)  fitted to (y - mean)^2 on the states B (not used for the mean, so these residuals are honest)
and the ratio sqrt(variance) / |mean| is evaluated on the states C. A fitted variance is an average over many states
with similar G4, so it does not have the small-sample problem of a standard deviation taken from K neighbours.
"""
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from states import CASES, case_of, sample_states

sys.dont_write_bytecode = True
N_A, N_B, N_C = (int(a) for a in sys.argv[1:4]) if len(sys.argv) > 3 else (4_000_000, 4_000_000, 2_000_000)
TREES = dict(learning_rate=0.1, max_iter=2000, max_leaf_nodes=31, min_samples_leaf=2000,
             early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, tol=0.0, random_state=0)
T0 = time.time()


def features(G4):
    Mp, Sp, M, S = G4.T                                   # M_{t-1}, S_{t-1}, M_t, S_t
    return np.column_stack([Mp, Sp, M, S, case_of(G4), M - Mp, S - Sp, M - S, Mp - Sp, S / M, Sp / Mp, Mp / M, Sp / S])


(_, GA, yA), (_, GB, yB), (_, GC, yC) = (sample_states(n, seed) for n, seed in [(N_A, 41), (N_B, 42), (N_C, 43)])
mean_fit = HistGradientBoostingRegressor(**TREES).fit(features(GA), yA)
var_fit = HistGradientBoostingRegressor(**TREES).fit(features(GB), (yB - mean_fit.predict(features(GB))) ** 2)
XC = features(GC)
mean, var = mean_fit.predict(XC), var_fit.predict(XC)
sq = (yC - mean) ** 2
print(f"states: {N_A:,} for the mean, {N_B:,} for the variance, {N_C:,} for the evaluation; "
      f"boosting iterations {mean_fit.n_iter_} and {var_fit.n_iter_};  {time.time() - T0:.0f} s")
print(f"fitted variance < 0 in {np.mean(var < 0):.5f} of the evaluation states (set to 0 for the ratio)")

pos = GC[:, 1] > 0
case = case_of(GC)
print("\ncalibration of the fitted variance on the evaluation states: mean of the fitted variance against the mean squared residual")
print(f"{'subset':<16}{'fitted':>10}{'squared residual':>18}{'se':>8}")
for label, m in [("all states", np.ones(N_C, bool)), ("S_{t-1} > 0", pos)] + [(CASES[c], case == c) for c in range(3)]:
    print(f"{label:<16}{var[m].mean():10.4f}{sq[m].mean():18.4f}{sq[m].std() / np.sqrt(m.sum()):8.4f}")
print("calibration by tenths of the fitted variance (S_{t-1} > 0): fitted, mean squared residual")
order = np.argsort(var[pos])
for part in np.array_split(order, 10):
    print(f"   {var[pos][part].mean():9.4f}{sq[pos][part].mean():9.4f}")

ratio = np.sqrt(np.maximum(var, 0)) / np.abs(mean)
rng = np.random.default_rng(0)
boot = [np.median(g) for g in np.array_split(ratio[pos][rng.permutation(pos.sum())], 40)]
q1, med, q3 = np.percentile(ratio[pos], [25, 50, 75])
print(f"\nmedian of sd(y | G4) / |E[y | G4]| over states with S_{{t-1}} > 0: {med:.4f}"
      f"   (se {np.std(boot, ddof=1) / np.sqrt(40):.4f} from 40 groups of states: sampling of the states only, not the fit)")
print(f"quartiles {q1:.4f}, {q3:.4f};  by case: " + ", ".join(f"{CASES[c]} {np.median(ratio[pos & (case == c)]):.4f}" for c in range(3)))
print(f"median fitted sd {np.median(np.sqrt(np.maximum(var[pos], 0))):.4f}, median |fitted mean| {np.median(np.abs(mean[pos])):.4f}")
print(f"total time {time.time() - T0:.0f} s")
