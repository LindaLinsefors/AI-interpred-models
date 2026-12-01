"""Self-check of the nearest-neighbour estimator on the real y, against a value that is known exactly.
python -B check_t2_swap.py

At t = 2 in the cases 'new maximum' and 'new runner-up', G4 fixes x_2 and the set {x_0, x_1}. Only the order of
x_0, x_1 is free, and both orders are equally likely, so

    Var(y | G4, t = 2) = (y(x_0, x_1, x_2) - y(x_1, x_0, x_2))^2 / 4      exactly.

Its mean over the cell is compared with the nearest-neighbour estimate on the same states, which never looks at the
swapped sequence. 2 million states with t = 2 per replicate: the density of the t = 2 cells in nn_estimator.py.
(The swap is used only here, as a known answer. No reported number uses it.)
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

from states import CASES, FREE, case_of, y_and_g4

sys.dont_write_bytecode = True
N, REPLICATES = 2_000_000, 8
out = {c: [] for c in (1, 2)}
for seed in range(REPLICATES):
    x = np.zeros((N, 10))
    x[:, :3] = np.random.default_rng(100 + seed).standard_normal((N, 3))
    t = np.full(N, 2)
    y, G4 = y_and_g4(x, t)
    y_swapped = y_and_g4(x[:, [1, 0, 2, 3, 4, 5, 6, 7, 8, 9]], t)[0]
    case = case_of(G4)
    for c in out:
        X, yc = G4[case == c][:, FREE[c]], y[case == c]
        j = cKDTree(X).query(X, k=2, workers=-1)[1][:, 1]
        out[c].append([np.mean((yc - y_swapped[case == c]) ** 2) / 4, np.mean((yc - yc[j]) ** 2) / 2, len(yc)])

print(f"E[Var(y | G4, t = 2) | case, t = 2]: exact value from the swap, and the nearest-neighbour estimate, on the same states")
print(f"({REPLICATES} independent replicates of {N:,} states with t = 2; se = sd over replicates / sqrt({REPLICATES}))")
print(f"{'case':<16}{'states/replicate':>18}{'exact':>10}{'se':>9}{'NN':>10}{'se':>9}{'NN - exact':>12}{'se':>9}{'relative':>10}")
for c, rows in out.items():
    exact, nn, n = np.array(rows).T
    se = lambda z: z.std(ddof=1) / np.sqrt(len(z))
    print(f"{CASES[c]:<16}{n.mean():18,.0f}{exact.mean():10.5f}{se(exact):9.5f}{nn.mean():10.5f}{se(nn):9.5f}"
          f"{(nn - exact).mean():12.5f}{se(nn - exact):9.5f}{(nn - exact).mean() / exact.mean():10.4f}")
