"""Per-cell sufficient statistics of the main case (>1,>1): for each age cell (a(M_t), a(S_t)) the Gram matrix of the
value parts V = [M+, M-, S+, S-], V'y, y'y, sum y, n.  Every formula within the rules is linear in V with coefficients
that depend on the cell only, so these statistics give its RSS exactly.
Run:  python -B cells.py <seed> <n_natural_states> <out.npz>
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from runner_given_four import L, ORD, W, w   # noqa: E402

AGE = 9 - np.arange(10)


def chunk(rng, n):
    t = rng.integers(2, 10, n)
    X = np.where(AGE <= t[:, None], rng.standard_normal((n, 10)), 0.0)
    h = np.zeros((n, 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    y = h[:, ORD] @ L
    win = np.where(AGE <= t[:, None], X, -np.inf)
    idx = np.argsort(-win, 1)[:, :2]
    val = np.take_along_axis(win, idx, 1)
    aM, aS = 9 - idx[:, 0], 9 - idx[:, 1]
    m = (aM >= 2) & (aS >= 2)
    M, S = val[m, 0], val[m, 1]
    V = np.column_stack([np.maximum(M, 0), np.minimum(M, 0), np.maximum(S, 0), np.minimum(S, 0)])
    return aM[m] * 10 + aS[m], V, y[m]


if __name__ == "__main__":
    seed, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    G, b, yy, sy, cnt = np.zeros((100, 4, 4)), np.zeros((100, 4)), np.zeros(100), np.zeros(100), np.zeros(100)
    for ss in np.random.SeedSequence(seed).spawn(max(n // 1_000_000, 1)):
        cell, V, y = chunk(np.random.default_rng(ss), min(n, 1_000_000))
        for i in range(4):
            b[:, i] += np.bincount(cell, V[:, i] * y, 100)
            for j in range(i, 4):
                G[:, i, j] += np.bincount(cell, V[:, i] * V[:, j], 100)
        yy += np.bincount(cell, y * y, 100)
        sy += np.bincount(cell, y, 100)
        cnt += np.bincount(cell, None, 100)
    iu = np.triu_indices(4, 1)
    G[:, iu[1], iu[0]] = G[:, iu[0], iu[1]]
    np.savez(HERE / out, G=G, b=b, yy=yy, sy=sy, n=cnt)
    N = cnt.sum()
    var = yy.sum() / N - (sy.sum() / N) ** 2
    # floor within the rules: free linear coefficients on V per cell
    rss = sum(yy[c] - b[c] @ np.linalg.lstsq(G[c], b[c], rcond=None)[0] for c in range(100) if cnt[c] > 0)
    print(f"seed {seed}: {int(N):,} main-case states, Var {var:.5f}, free per cell {100 * rss / N / var:.4f}%")
