"""A different reading of "when M and S arrived": the arrival steps p = t - age (counted from the start of the sequence)
instead of the ages (counted back from the current step), with t not fixed.  Nearest-neighbour estimate as in v7_nn.py
(no sampler).  With t fixed the two readings are the same set.

Run:  python -B v7_positions.py normal 14 > v7_positions_normal.txt      (about 3 min)
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402
from v7_nn import gen                                                 # noqa: E402


def main(dist, millions, seed=58, workers=14):
    per = int(millions * 1e6 / workers) // 500_000 * 500_000
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(gen, [(s, per, dist) for s in np.random.SeedSequence(seed).spawn(workers)]))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    N = len(d["y"])
    print(f"inputs iid {dist}: {N:,} natural states; Var(y) = {d['y'].var():.4f}")
    print("| pair | V with the two ages (t free) | V with the two arrival steps (t free) | V with ages and t (= arrival steps and t) |")
    print("|---|---|---|---|")
    for pair, (kM, kaM, kS, kaS) in L.PAIRS.items():
        out = []
        for key in (d[kaM] * 10 + d[kaS], (d["t"] - d[kaM]) * 10 + (d["t"] - d[kaS]), d[kaM] * 10 + d[kaS] + 100 * d["t"]):
            half, order = np.full(N, np.nan), np.argsort(key, kind="stable")
            for idx in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
                if len(idx) > 1:
                    pts = np.column_stack([d[kM][idx], d[kS][idx]])
                    jj = cKDTree(pts).query(pts, k=[2], workers=-1)[1][:, 0]
                    half[idx] = (d["y"][idx] - d["y"][idx][jj]) ** 2 / 2
            out.append(f"{np.nanmean(half):.4f} ± {np.nanstd(half) / np.sqrt(N / 2):.4f}")
        print(f"| {pair} | " + " | ".join(out) + " |", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
