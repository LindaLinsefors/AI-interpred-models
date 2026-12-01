"""Where the compact formula falls short: excess over free cells per cell (validation, in 0.001 points of Var(y)),
and its A, B against the free tables.  Compact formula (5 amplitudes):
    y = D [Mp+ (a N - a1 J) + S+ (b - b1 Y + c sin(42.75 deg e))]
"""
import numpy as np

from hlib import FIT_SEEDS, VAL_SEEDS, VAR_Y, Model, aMp, aS, blocks, diag, e, free_cells, m, rss_cells, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
W = np.radians(42.75)
D = np.where(m >= 2, 0.9735 ** (m - 2.0), 1.0)
N, J, Y = (~diag).astype(float), (aMp == 1) * 1.0, ((aS < aMp) & (aS <= 1)) * 1.0


def design(s):
    FA, FB = blocks(np.column_stack([D * N, -D * J]), np.column_stack([D, -D * Y, D * np.sin(W * e)]))
    FA[:, 2:] += np.column_stack([D * diag, np.zeros(100), D * diag * np.sin(W * e)])
    return FA, FB


mod = Model("compact", design).fit(fit)
A0, B0 = free_cells(fit)
ex = (rss_cells(mod.A, mod.B, val) - rss_cells(A0, B0, val)) / val["n"].sum() / VAR_Y * 1e5
np.set_printoptions(precision=1, suppress=True, linewidth=180)
print(f"validation left {mod.left(val):.4%}; amplitudes {np.round(mod.th, 3)}")
print("excess per cell, 0.001 points (rows aMp = 1..9, columns aS = 0..9)")
print(ex.reshape(10, 10)[1:])
print("excess by row (aMp) and by column (aS):", np.round(ex.reshape(10, 10)[1:].sum(1), 0), np.round(ex.reshape(10, 10).sum(0), 0))
np.set_printoptions(precision=2)
print("\nA of the formula (rows aMp, cols aS)\n", mod.A.reshape(10, 10)[1:], "\nfree A\n", A0.reshape(10, 10)[1:])
print("\nB of the formula\n", mod.B.reshape(10, 10)[1:], "\nfree B\n", B0.reshape(10, 10)[1:])
