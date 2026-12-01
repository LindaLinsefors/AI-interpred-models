"""Estimator (b): flexible regression of y on G4, scored on held-out sequences.     python -B gbt_estimator.py

For any function g:   E[(y - g(G4))^2] = E[Var(y | G4)] + E[(g(G4) - E[y | G4])^2]  >=  V4,
so the mean squared residual on held-out states is an upper bound on V4 (up to the sampling noise of the test set).
The same holds inside any subset of states that the regressors determine, and for the other sets of regressors:
'G4,t' (G4 and the step t) and 'Mt,St' (the two current values only).

Three fits per set of regressors:
  lines          least squares, piecewise linear: y ~ [1, G, max(G, 0)] separately in each case ('G4'), in each case
                 and step ('G4,t'), or once for all states ('Mt,St')
  trees          gradient-boosted trees for y (features: G, the case, differences and ratios that trees cannot build)
  lines + trees  the same trees fitted to the residual of `lines`
"""
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from states import CASES, case_of, group_means, mean_se, neighbours, sample_states

sys.dont_write_bytecode = True
N_TRAIN, N_TEST = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (4_000_000, 8_000_000)   # smaller: testing only
TREES = dict(learning_rate=0.1, max_iter=2000, max_leaf_nodes=31, min_samples_leaf=2000,
             early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, tol=0.0, random_state=0)
T0 = time.time()


def tree_features(kind, t, G4):
    Mp, Sp, M, S = G4.T                                   # M_{t-1}, S_{t-1}, M_t, S_t
    if kind == "Mt,St":
        return np.column_stack([M, S, M - S, S / M])
    X = [Mp, Sp, M, S, case_of(G4), M - Mp, S - Sp, M - S, Mp - Sp, S / M, Sp / Mp, Mp / M, Sp / S]
    return np.column_stack(X + [t] * (kind == "G4,t"))


def lines(kind, t, G4, y=None, coef=None):
    """Piecewise-linear least squares inside each cell. Fits when y is given, otherwise applies coef. Returns (prediction, coef)."""
    cell = {"G4": case_of(G4), "G4,t": case_of(G4) * 10 + t, "Mt,St": np.zeros(len(t), np.int8)}[kind]
    g = G4[:, [2, 3]] if kind == "Mt,St" else G4
    D = np.column_stack([np.ones(len(g)), g, np.maximum(g, 0)])
    if coef is None:
        coef = {c: np.linalg.lstsq(D[cell == c], y[cell == c], rcond=None)[0] for c in np.unique(cell)}
    pred = np.empty(len(g))
    for c, b in coef.items():
        pred[cell == c] = D[cell == c] @ b
    return pred, coef


train, test = sample_states(N_TRAIN, seed=31), sample_states(N_TEST, seed=32)        # (t, G4, y); different sequences
(t, G4, y), (tt, G4t, yt) = train, test
case_t = case_of(G4t)
nn = neighbours(G4t, case_t, tt, 1)[0]                    # estimator (a) on the test states, for a paired comparison
print(f"train {N_TRAIN:,} states, test {N_TEST:,} states of other sequences (one step per sequence, t uniform on 2..9)")
print(f"trees: HistGradientBoostingRegressor({', '.join(f'{k}={v}' for k, v in TREES.items())})")
print("se of a mean squared residual: sd of the squared residuals / sqrt(test states).")
print("NN: the nearest-neighbour estimate (a) on the same test states. excess = (lines + trees) - NN, state by state on the")
print("same states, so most of the sampling noise cancels; its se is from 64 groups of test states (approximate: neighbour")
print("pairs straddle groups). excess estimates E[(fit - E[y | regressors])^2] >= 0, plus the small bias of NN with the sign reversed.")
SUBSETS = {"G4": [("all states", np.ones(N_TEST, bool))] + [(CASES[c], case_t == c) for c in range(3)]
                 + [("S_{t-1} > 0", G4t[:, 1] > 0)],
           "G4,t": [(f"t = {s}", tt == s) for s in range(2, 10)] + [("all states", np.ones(N_TEST, bool))],
           "Mt,St": [("all states", np.ones(N_TEST, bool))]}

for kind, subsets in SUBSETS.items():
    base, coef = lines(kind, t, G4, y)
    base_t = lines(kind, tt, G4t, coef=coef)[0]
    X, Xt = tree_features(kind, t, G4), tree_features(kind, tt, G4t)
    sq, iters = {"lines": (yt - base_t) ** 2}, {}
    for name, target, offset in [("trees", y, 0.0), ("lines + trees", y - base, base_t)]:
        model = HistGradientBoostingRegressor(**TREES).fit(X, target)
        sq[name], iters[name] = (yt - offset - model.predict(Xt)) ** 2, model.n_iter_
    e = 0.5 * (yt - yt[nn[kind]]) ** 2
    print(f"\n=== held-out mean squared residual of y given {kind}: an upper bound on E[Var(y | {kind}) | subset] ===")
    print(f"boosting iterations: {iters};  {time.time() - T0:.0f} s")
    print(f"{'subset':<15}{'test states':>12}{'Var y':>9}" + "".join(f"{name:>15}{'se':>8}" for name in sq)
          + f"{'NN':>10}{'excess':>10}{'se':>8}{'(lines + trees) / Var y':>26}")
    for label, m in subsets:
        cells = "".join(f"{sq[name][m].mean():15.4f}{sq[name][m].std() / np.sqrt(m.sum()):8.4f}" for name in sq)
        excess, se = mean_se(group_means(sq["lines + trees"] - e, m))
        print(f"{label:<15}{m.sum():12,}{yt[m].var():9.4f}{cells}{e[m].mean():10.4f}{np.mean((sq['lines + trees'] - e)[m]):10.4f}{se:8.4f}"
              f"{sq['lines + trees'][m].mean() / yt[m].var():26.5f}")
print(f"\ntotal time {time.time() - T0:.0f} s")
