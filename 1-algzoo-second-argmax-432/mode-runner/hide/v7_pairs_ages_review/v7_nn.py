"""V = E[Var(y | pair, ages [, t])] from natural states only, with no conditional sampler and no derivation.

Every natural state i is matched with the k-th nearest other natural state j that has exactly the same two ages
(and the same t, for the third set), nearest in the plane of the two values.  y_i and y_j are independent given
the matched quantities (the match does not look at y), so
    E[(y_i - y_j)^2] / 2 = V + (difference of the conditional means over the distance d)^2 / 2 + O(d),
and the excess shrinks with the distance.  It is reported for k = 1, 2, 4, 8 with the mean squared distance, and
extrapolated linearly in the mean squared distance to 0.

Run:  python -B v7_nn.py normal 28 > v7_nn_normal.txt        (28 = millions of natural states; about 5 min)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402

KS = (1, 2, 4, 8)
LEAD = {"normal": {"M_t, S_t": (0.5728, 0.5474), "M_t, S_{t-1}": (1.4108, 1.3564), "M_{t-1}, S_t": (0.5722, 0.5471), "M_{t-1}, S_{t-1}": (1.1793, np.nan)},
        "uniform": {"M_t, S_t": (0.2416, 0.2312), "M_t, S_{t-1}": (0.5319, 0.5121), "M_{t-1}, S_t": (0.2421, 0.2312), "M_{t-1}, S_{t-1}": (0.4495, 0.4444)}}


def gen(args):
    seed, n, dist = args
    rng, out = np.random.default_rng(seed), []
    for _ in range(n // 500_000):
        X, t = L.natural(rng, 500_000, dist)
        d = L.desc(X, t)
        d["y"] = L.y_age(X)
        out.append({k: d[k] for k in ("y", "t", "M", "S", "Mp", "Sp", "aM", "aS", "aMp", "aSp", "case")})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def nn_estimate(d, pair, with_t):
    kM, kaM, kS, kaS = L.PAIRS[pair]
    key = d[kaM] * 10 + d[kaS] + (100 * d["t"] if with_t else 0)
    order = np.argsort(key, kind="stable")
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    half, dist2, used = np.full((len(key), len(KS)), np.nan), np.full((len(key), len(KS)), np.nan), 0
    for idx in np.split(order, cuts):
        if len(idx) <= max(KS):
            continue
        pts = np.column_stack([d[kM][idx], d[kS][idx]])
        dd, jj = cKDTree(pts).query(pts, k=[k + 1 for k in KS], workers=-1)
        half[idx] = (d["y"][idx][:, None] - d["y"][idx][jj]) ** 2 / 2
        dist2[idx] = dd ** 2
        used += len(idx)
    return half, dist2, used


def main(dist, millions, seed=31, workers=14):
    t0 = time.time()
    n = int(millions * 1e6 / workers) // 500_000 * 500_000
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(gen, [(s, n, dist) for s in np.random.SeedSequence(seed).spawn(workers)]))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    N = len(d["y"])
    print(f"inputs iid {dist}: {N:,} natural states; Var(y) = {d['y'].var():.4f}; {time.time() - t0:.0f} s")
    print("| pair | also fixed | lead's V | nearest neighbour k = 1 (s.e.) | k = 2 | k = 4 | k = 8 | mean squared distance, k = 1 .. 8 | extrapolated to distance 0 | same on the first quarter of the states "
          "| k = 1 by case: below, new runner-up, new maximum | states used |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for pair in L.PAIRS:
        for with_t in (False, True):
            half, d2, used = nn_estimate(d, pair, with_t)
            ok = np.isfinite(half[:, 0])
            v, m2 = half[ok].mean(0), d2[ok].mean(0)
            slope, icpt = np.polyfit(m2, v, 1)
            q = {k: a[:N // 4] for k, a in d.items()}
            hq, dq, _ = nn_estimate(q, pair, with_t); okq = np.isfinite(hq[:, 0])
            icq = np.polyfit(dq[okq].mean(0), hq[okq].mean(0), 1)[1]
            by_case = " ".join(f"{half[ok & (d['case'] == c), 0].mean():.3f}" for c in range(3))
            print(f"| {pair} | {'ages and t' if with_t else 'ages'} | {LEAD[dist][pair][with_t]:.4f} | {v[0]:.4f} ({half[ok, 0].std() / np.sqrt(ok.sum()):.4f}) | "
                  + " | ".join(f"{a:.4f}" for a in v[1:]) + " | " + " ".join(f"{a:.1e}" for a in m2)
                  + f" | {icpt:.4f} | {icq:.4f} (k = 1: {hq[okq, 0].mean():.4f}) | {by_case} | {used / N:.5f} |", flush=True)
    print(f"total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
