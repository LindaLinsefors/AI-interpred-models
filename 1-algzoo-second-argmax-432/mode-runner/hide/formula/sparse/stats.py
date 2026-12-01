"""Per-cell sufficient statistics for linear models  y ~ sum_j v_j(Mp, S) g_j(aMp, aS).

Any such model is linear in the value factors v (below) times functions of the cell (aMp, aS), so its least-squares
fit and its mean squared error on a data set need only, per cell, G = sum v v^T, r = sum v y, n and sum y^2.

Cells: aMp = 1..9, aS = 0..9, index 10 (aMp - 1) + aS (90 cells).
Value factors: Mp+, S+, Mp-, S-, 1, [S > 0], lam(S) = phi(S) / Phi(S)   (x+ = max(x, 0), x- = min(x, 0)).
The last two are only for a diagnostic (they are not of the allowed form "Mp+, S+, Mp, S or 1").

Splits: train = seeds 300..315, val = seeds 400..407 (1,000,000 states each; seed 2 is the bench and is not used).
Run:  python -B stats.py      (about 2 min)  ->  stats.npz
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fdata import data      # noqa: E402

SPLITS = {"train": range(300, 316), "val": range(400, 408)}
NAMES = ("Mp+", "S+", "Mp-", "S-", "1", "[S>0]", "lam(S)")


def factors(Mp, S):
    return np.column_stack([np.maximum(Mp, 0), np.maximum(S, 0), np.minimum(Mp, 0), np.minimum(S, 0), np.ones(len(S)),
                            (S > 0).astype(float), norm.pdf(S) / norm.cdf(S)])


def cell(aMp, aS):
    return 10 * (aMp - 1) + aS


def main():
    out = {}
    for split, seeds in SPLITS.items():
        G, r, n, yy = np.zeros((90, 7, 7)), np.zeros((90, 7)), np.zeros(90), np.zeros(90)
        for seed in seeds:
            d = data(1_000_000, seed)
            V, c, y = factors(d["Mp"], d["S"]), cell(d["aMp"], d["aS"]), d["y"]
            for k in np.unique(c):
                g = c == k
                G[k] += V[g].T @ V[g]; r[k] += V[g].T @ y[g]; n[k] += g.sum(); yy[k] += y[g] @ y[g]
            print(f"{split} seed {seed}: done", flush=True)
        out.update({f"{split}_G": G, f"{split}_r": r, f"{split}_n": n, f"{split}_yy": yy})
        N = n.sum()
        mean = r[:, 4].sum() / N
        print(f"{split}: {int(N):,} states, mean y {mean:.4f}, Var(y) {yy.sum() / N - mean ** 2:.4f}")
    np.savez(HERE / "stats.npz", names=np.array(NAMES), **out)


if __name__ == "__main__":
    main()
