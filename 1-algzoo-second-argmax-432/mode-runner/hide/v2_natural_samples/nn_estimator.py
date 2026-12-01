"""Estimator (a): nearest-neighbour differences on naturally sampled states.     python -B nn_estimator.py

For a state i let j(i) be its nearest neighbour in the conditioning variables G among the other states (all states
come from different sequences).  With m(G) = E[y | G] and v(G) = Var(y | G),

    E[(y_i - y_j)^2 / 2] = E[v(G_i)]  +  E[(m(G_i) - m(G_j))^2] / 2  +  E[v(G_j) - v(G_i)] / 2 .

The first term is the wanted E[Var(y | G)]; the other two ("slope term", "variance shift") vanish like the squared
neighbour distance, n^(-2/dim).  So the N states are cut into 64, 16, 4, 1 independent blocks and the search is done
inside each block: the same states at four densities.  Standard errors come from the 64 independent blocks.
"""
import sys
import time

import numpy as np

from states import CASES, FREE, case_of, group_means, mean_se, neighbours, sample_states

sys.dont_write_bytecode = True
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16_000_000        # a smaller N is only for testing the script
BLOCKS = [64, 16, 4, 1]                                  # blocks of 0.25, 1, 4, 16 million states
SIZES = [f"{N // nb / 1e6:g}M" for nb in BLOCKS]         # column labels: states per block
T0 = time.time()


def ols(X, z):
    return X @ np.linalg.solve(X.T @ X, X.T @ z)


def surrogate(g, z):
    """Smooth stand-ins for E[z | g] (piecewise linear in each coordinate) and Var(z | g) (a quadratic form, >= 0)."""
    f = ols(np.column_stack([np.ones(len(g)), g, np.maximum(g, 0)]), z)
    d = g.shape[1]
    s2 = ols(np.column_stack([g[:, a] * g[:, b] for a in range(d) for b in range(a, d)]), (z - f) ** 2)
    return f, np.maximum(s2, 0)


# ---------------------------------------------------------------- states
t, G4, y = sample_states(N, seed=20261125)
case = case_of(G4)
print(f"{N:,} states (one per sequence, t uniform on 2..9), sampled in {time.time() - T0:.0f} s")

ROWS = ([("G4", "all states", np.ones(N, bool))]
        + [("G4", CASES[c], case == c) for c in range(3)]
        + [("G4", "S_{t-1} > 0", G4[:, 1] > 0)]
        + [("G4,t", f"t = {s}", t == s) for s in range(2, 10)]
        + [("G4,t", "all states", np.ones(N, bool)), ("Mt,St", "all states", np.ones(N, bool))])

print("\n=== shares, mean and variance of y (se of a variance: sqrt((m4 - var^2) / n)) ===")
print(f"{'subset':<16}{'share':>9}{'exact':>9}{'mean y':>10}{'se':>8}{'Var y':>10}{'se':>8}")
exact = {"all states": 1, "below": 1 - 2 * np.mean(1 / np.arange(3, 11)), "new maximum": np.mean(1 / np.arange(3, 11)),
         "new runner-up": np.mean(1 / np.arange(3, 11)), **{f"t = {s}": 1 / 8 for s in range(2, 10)}}
VAR = {}
for _, label, m in ROWS[:13]:
    z = y[m]
    VAR[label] = z.var()
    se_var = np.sqrt((np.mean((z - z.mean()) ** 4) - z.var() ** 2) / len(z))
    ex = f"{exact[label]:9.5f}" if label in exact else " " * 9
    print(f"{label:<16}{m.mean():9.5f}{ex}{z.mean():10.4f}{z.std() / np.sqrt(len(z)):8.4f}{z.var():10.4f}{se_var:8.4f}")

# ---------------------------------------------------------------- surrogates with known answers (self-checks)
# f: a function of the conditioning variables alone, so its true conditional variance is 0 (shows the slope term).
# y_syn = f + sqrt(s2) * noise: true E[Var(y_syn | G)] = mean of s2 (checks the whole estimator).
f, s2 = ({k: np.empty(N) for k in ("G4", "G4,t")} for _ in range(2))
for c in range(3):
    f["G4"][case == c], s2["G4"][case == c] = surrogate(G4[case == c][:, FREE[c]], y[case == c])
    for s in range(2, 10):                               # fitted per step, for the condition (G4, t)
        m = (case == c) & (t == s)
        f["G4,t"][m], s2["G4,t"][m] = surrogate(G4[m][:, FREE[c]], y[m])
f["Mt,St"], s2["Mt,St"] = surrogate(G4[:, [2, 3]], y)
noise = np.random.default_rng(1).standard_normal(N)
y_syn = {k: f[k] + np.sqrt(s2[k]) * noise for k in f}
print("\nR^2 of the surrogate f for y:  " + ",  ".join(f"{k}: {1 - np.mean((y - f[k]) ** 2) / y.var():.4f}" for k in f))

# ---------------------------------------------------------------- the four densities
est, groups, slope, shift, syn, groups_syn = ({} for _ in range(6))
print("\nmedian distance to the nearest neighbour ('G4' search, unscaled coordinates)")
print(f"{'states per block':<18}" + "".join(f"{c:>16}" for c in CASES))
for nb in BLOCKS:
    j, dist = neighbours(G4, case, t, nb)
    print(f"{N // nb:<18,}" + "".join(f"{np.median(dist[case == c]):16.5f}" for c in range(3)) + f"     ({time.time() - T0:.0f} s)")
    for k in j:
        e, e_syn = 0.5 * (y - y[j[k]]) ** 2, 0.5 * (y_syn[k] - y_syn[k][j[k]]) ** 2
        for r, (key, label, m) in enumerate(ROWS):
            if key == k:
                est[nb, r], groups[nb, r] = e[m].mean(), group_means(e, m)
                syn[nb, r], groups_syn[nb, r] = e_syn[m].mean(), group_means(e_syn, m)
                slope[nb, r] = 0.5 * np.mean((f[k] - f[k][j[k]])[m] ** 2)
                shift[nb, r] = 0.5 * np.mean((s2[k][j[k]] - s2[k])[m])
mutual = {k: j[k][j[k]] == np.arange(N) for k in ("G4", "Mt,St")}      # at the highest density: is i the neighbour of its neighbour?

# two other metrics at the highest density: coordinates divided by their sd; coordinates times the slope of y on them
sd = {c: G4[case == c][:, FREE[c]].std(0) for c in range(3)} | {None: G4[:, [2, 3]].std(0)}
beta = {c: np.abs(np.linalg.lstsq(np.column_stack([np.ones(m.sum()), G4[m][:, cols]]), y[m], rcond=None)[0][1:])
        for c, m, cols in [(0, case == 0, FREE[0]), (1, case == 1, FREE[1]), (2, case == 2, FREE[2]), (None, np.ones(N, bool), [2, 3])]}
alt = {}
for name, scale in [("divided by sd", lambda X, c: X / sd[c]), ("times |slope|", lambda X, c: X * beta[c])]:
    j, _ = neighbours(G4, case, t, 1, scale)
    alt[name] = [np.mean(0.5 * (y - y[j[k]])[m] ** 2) for k, label, m in ROWS]
print(f"other metrics done ({time.time() - T0:.0f} s)")
print("|slope| of y on the free coordinates, per case: " + ";  ".join(f"{CASES[c]}: {np.round(beta[c], 2)}" for c in range(3))
      + f";  (M_t, S_t): {np.round(beta[None], 2)}")

# ---------------------------------------------------------------- tables
COND = {"G4": "E[Var(y|G4)]", "G4,t": "E[Var(y|G4,t)]", "Mt,St": "E[Var(y|Mt,St)]"}
print("\n=== nearest-neighbour estimates of E[Var(y | condition) | subset], by states per block ===")
print("Columns: states per block. se: from the 64 independent blocks of the first column (every column averages the same")
print("states, so it applies to each). drop = first - last column, se from the 64 blocks; an excess ~ n^(-2/3) would leave")
print("drop/15 in the last column (drop/63 if ~ 1/n). bias = slope term + variance shift of the surrogates (self-checks 1")
print("and 2) in the last column. final = last column - bias. ratio = final / Var y.")
print(f"{'condition':<17}{'subset':<15}" + "".join(f"{s:>9}" for s in SIZES)
      + f"{'se':>8}{'drop':>9}{'se':>8}{'bias':>9}{'final':>9}{'Var y':>9}{'ratio':>9}{'se':>8}")
for r, (k, label, m) in enumerate(ROWS):
    se = mean_se(groups[64, r])[1]
    drop, se_drop = mean_se(groups[64, r] - groups[1, r])
    var, bias = VAR[label], slope[1, r] + shift[1, r]
    print(f"{COND[k]:<17}{label:<15}" + "".join(f"{est[nb, r]:9.4f}" for nb in BLOCKS)
          + f"{se:8.4f}{drop:9.4f}{se_drop:8.4f}{bias:9.5f}{est[1, r] - bias:9.4f}{var:9.4f}{(est[1, r] - bias) / var:9.5f}{se / var:8.5f}")

print("\n=== the last column again, with rescaled coordinates in the neighbour search ===")
print(f"{'condition':<17}{'subset':<15}{'unscaled':>10}" + "".join(f"{name:>16}" for name in alt))
for r, (k, label, m) in enumerate(ROWS):
    print(f"{COND[k]:<17}{label:<15}{est[1, r]:10.4f}" + "".join(f"{alt[name][r]:16.4f}" for name in alt))

print("\n=== self-check 1: slope term, the estimator applied to the surrogate f (a function of the condition: true value 0) ===")
print(f"{'condition':<17}{'subset':<15}" + "".join(f"{s:>12}" for s in SIZES))
for r, (k, label, m) in enumerate(ROWS):
    print(f"{COND[k]:<17}{label:<15}" + "".join(f"{slope[nb, r]:12.6f}" for nb in BLOCKS))

print("\n=== self-check 2: variance shift, mean of (s2_j - s2_i) / 2 for the surrogate variance s2 (true value 0) ===")
for r, (k, label, m) in enumerate(ROWS):
    print(f"{COND[k]:<17}{label:<15}" + "".join(f"{shift[nb, r]:12.6f}" for nb in BLOCKS))

print("\n=== self-check 3: the estimator on y_syn = f + sqrt(s2) * noise; the true answer is mean(s2) ===")
print("se: of the estimate, from the 64 blocks of the first column (the estimate and mean(s2) use the same states).")
print(f"{'condition':<17}{'subset':<15}" + "".join(f"{s:>12}" for s in SIZES) + f"{'mean(s2)':>12}{'se':>9}{'(last - true) / se':>20}")
for r, (k, label, m) in enumerate(ROWS):
    true, se = s2[k][m].mean(), mean_se(groups_syn[64, r])[1]
    print(f"{COND[k]:<17}{label:<15}" + "".join(f"{syn[nb, r]:12.4f}" for nb in BLOCKS)
          + f"{true:12.4f}{se:9.4f}{(syn[1, r] - true) / se:20.2f}")

print("\n=== self-check 4: orderings that must hold (law of total variance) ===")
v4, v4t, v2 = est[1, 0], est[1, 13], est[1, 14]
print(f"E[Var(y|G4,t)] = {v4t:.4f}  <=  V4 = E[Var(y|G4)] = {v4:.4f}  <=  V2 = E[Var(y|Mt,St)] = {v2:.4f}  <=  Var(y) = {VAR['all states']:.4f}")
print(f"V4 from the cases: sum of share * E[Var(y|G4) | case] = {sum((case == c).mean() * est[1, 1 + c] for c in range(3)):.4f}")
print(f"mean over t of E[Var(y|G4,t) | t] = {np.mean([est[1, 5 + s] for s in range(8)]):.4f}")

print("\n=== self-check 5: share of states that are the nearest neighbour of their own nearest neighbour ===")
print("For points scattered at random it is 6 pi / (8 pi + 3 sqrt(3)) = 0.6215 in 2 dimensions and 16/27 = 0.5926 in 3.")
print(";  ".join(f"{CASES[c]} ({len(FREE[c])} coordinates): {mutual['G4'][case == c].mean():.4f}" for c in range(3))
      + f";  (M_t, S_t), all states: {mutual['Mt,St'].mean():.4f}")
print(f"\ntotal time {time.time() - T0:.0f} s")
