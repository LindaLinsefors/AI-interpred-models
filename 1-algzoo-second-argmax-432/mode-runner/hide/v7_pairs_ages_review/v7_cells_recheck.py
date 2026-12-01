"""Fresh states for the three cells that v7_cells.py flagged for uniform inputs (abs z a little above 3, about 4 of the
1,513 cells expected by chance): the lead's sampler on up to 60,000 states of the cell (K = 16) against nearest neighbours.

Run:  python -B v7_cells_recheck.py uniform 28 > v7_cells_recheck_uniform.txt       (about 2 min)
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402

CELLS = [("M_t, S_t", 8, 0, 7), ("M_t, S_{t-1}", 4, 2, 3), ("M_{t-1}, S_t", 8, 6, 5)]     # pair, t, age of the maximum, age of the runner-up


def gen(args):
    seed, n, dist = args
    rng, out = np.random.default_rng(seed), [[] for _ in CELLS]
    for _ in range(n // 500_000):
        X, t = L.natural(rng, 500_000, dist)
        d = L.desc(X, t)
        for i, (pair, tc, a1, a2) in enumerate(CELLS):
            kM, kaM, kS, kaS = L.PAIRS[pair]
            g = (t == tc) & (d[kaM] == a1) & (d[kaS] == a2)
            out[i].append((X[g], t[g]))
    return [(np.concatenate([a for a, _ in o]), np.concatenate([b for _, b in o])) for o in out]


def main(dist, millions, workers=14, K=16, m=60_000):
    sys.path.insert(0, str(L.HERE.parent))
    import runner_pairs_ages as lead
    per = int(millions * 1e6 / workers) // 500_000 * 500_000
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(gen, [(s, per, dist) for s in np.random.SeedSequence(90).spawn(workers)]))
    rng = np.random.default_rng(91)
    print(f"inputs iid {dist}, {per * workers:,} natural states")
    print("| pair | t | ages | states of the cell | lead's sampler, t fixed: V in the cell | t free, same states | nearest neighbour k = 1 | k = 4 | z (t fixed against k = 1) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for i, (pair, tc, a1, a2) in enumerate(CELLS):
        kM, kaM, kS, kaS = L.PAIRS[pair]
        X = np.concatenate([p[i][0] for p in parts]); t = np.concatenate([p[i][1] for p in parts])
        d, y = L.desc(X, t), L.y_age(X)
        pts = np.column_stack([d[kM], d[kS]])
        jj = cKDTree(pts).query(pts, k=[2, 5], workers=-1)[1]
        half = (y[:, None] - y[jj]) ** 2 / 2
        s = {k: a[:m] for k, a in d.items()}
        v = {}
        for fix_t in (True, False):
            Xf, tf = lead.resample(rng, s, K, pair, dist, fix_t)
            v[fix_t] = L.y_age(Xf.reshape(-1, 10)).reshape(tf.shape).var(1, ddof=1)
        se = lambda a: a.std() / np.sqrt(len(a))
        z = (v[True].mean() - half[:, 0].mean()) / np.hypot(se(v[True]), se(half[:, 0]) * np.sqrt(2))
        print(f"| {pair} | {tc} | ({a1}, {a2}) | {len(y):,} | {v[True].mean():.4f} ± {se(v[True]):.4f} | {v[False].mean():.4f} ± {se(v[False]):.4f} "
              f"| {half[:, 0].mean():.4f} ± {se(half[:, 0]) * np.sqrt(2):.4f} | {half[:, 1].mean():.4f} | {z:+.2f} |", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
