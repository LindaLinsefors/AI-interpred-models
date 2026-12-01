"""Cell by cell: the lead's sampler against the nearest-neighbour estimate from natural states (no sampler, no derivation).

A cell is one combination of the two fixed ages (and of t, for the third set).  In each cell
  lead:  mean over the natural states of the cell of the variance of y within the group that resample() makes for the state;
  nn:    mean over the natural states of the cell of (y_i - y_j)^2 / 2, j = nearest other state of the cell in the two values.
An error of the sampler in rare configurations (old ages, late steps) would show here and not in the total.

Run:  python -B v7_cells.py normal 14 > v7_cells_normal.txt       (14 = millions of natural states; about 5 min)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402
from v7_nn import gen                                                 # noqa: E402


def main(dist, millions, n=400_000, K=8, seed=41, workers=14, block=50_000):
    sys.path.insert(0, str(L.HERE.parent))
    import runner_pairs_ages as lead
    t0 = time.time()
    per = int(millions * 1e6 / workers) // 500_000 * 500_000
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(gen, [(s, per, dist) for s in np.random.SeedSequence(seed).spawn(workers)]))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    N = len(d["y"])
    rng = np.random.default_rng(seed + 1)
    s = {k: a[:n] for k, a in d.items()}
    print(f"inputs iid {dist}: {N:,} natural states for the nearest-neighbour estimate, the lead's sampler on the first {n:,} of them with K = {K}; {time.time() - t0:.0f} s")
    print("z = (lead - nn) / s.e. per cell (s.e. of nn enlarged by sqrt 2, since a pair of mutual neighbours enters twice); cells with at least 200 of the "
          f"{n:,} states.  nn carries a small upward bias from the distance between neighbours, largest in sparse cells.")
    print("\n| pair | also fixed | cells | share of states in them | rms z | largest abs z | cells above 3 | total: lead | total: nn | by oldest fixed age 1..9: lead | nn |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    notes = []
    for pair, (kM, kaM, kS, kaS) in L.PAIRS.items():
        for fix_t in (False, True):
            key = d[kaM] * 10 + d[kaS] + (100 * d["t"] if fix_t else 0)
            half = np.full(N, np.nan)
            order = np.argsort(key, kind="stable")
            for idx in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
                if len(idx) > 1:
                    pts = np.column_stack([d[kM][idx], d[kS][idx]])
                    jj = cKDTree(pts).query(pts, k=[2], workers=-1)[1][:, 0]
                    half[idx] = (d["y"][idx] - d["y"][idx][jj]) ** 2 / 2
            v = []
            for i in range(0, n, block):
                Xf, tf = lead.resample(rng, {k: a[i:i + block] for k, a in s.items()}, K, pair, dist, fix_t)
                v.append(L.y_age(Xf.reshape(-1, 10)).reshape(tf.shape).var(1, ddof=1))
            v = np.concatenate(v)
            zs, share = [], 0
            for c in np.unique(key[:n]):
                a, b = key[:n] == c, (key == c) & np.isfinite(half)
                if a.sum() < 200 or b.sum() < 200:
                    continue
                z = (v[a].mean() - half[b].mean()) / np.hypot(v[a].std() / np.sqrt(a.sum()), half[b].std() / np.sqrt(b.sum() / 2))
                zs.append(z); share += a.sum()
                if abs(z) > 3:
                    notes.append(f"{pair}, {'ages and t' if fix_t else 'ages'}: cell t = {c // 100 if fix_t else 'free'}, ages ({c % 100 // 10}, {c % 10}): lead {v[a].mean():.4f} "
                                 f"({a.sum():,} groups), nn {half[b].mean():.4f} ({b.sum():,} states), z = {z:+.2f}")
            zs = np.array(zs)
            old = np.maximum(d[kaM], d[kaS])
            by_l = " ".join(f"{v[old[:n] == a].mean():.3f}" for a in range(1, 10))
            by_n = " ".join(f"{np.nanmean(half[old == a]):.3f}" for a in range(1, 10))
            print(f"| {pair} | {'ages and t' if fix_t else 'ages'} | {len(zs)} | {share / n:.4f} | {np.sqrt((zs ** 2).mean()):.2f} | {np.abs(zs).max():.2f} | {np.sum(np.abs(zs) > 3)} "
                  f"| {v.mean():.4f} ± {v.std() / np.sqrt(n):.4f} | {np.nanmean(half):.4f} ± {np.nanstd(half) / np.sqrt(N / 2):.4f} | {by_l} | {by_n} |", flush=True)
    print("\ncells with abs z above 3:" + ("" if notes else " none"))
    for ln in notes:
        print("  " + ln)
    print(f"total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
