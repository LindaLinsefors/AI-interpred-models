"""Replication of the two largest z of v9_brute_*.txt (seeded lines, |z| = 3.39 and 3.54) on fresh natural states.

Seeded test: natural states near a target (largest tolerance) are given to resample(); if it is exact, the fresh
states have the same distribution as the natural ones.  Here with new seeds, ALL kept states and K = 8 fresh
states each, for every target of the two combinations concerned.

Run:  python -B v9_seeded.py normal 300 > v9_seeded_normal.txt
      python -B v9_seeded.py normal 400 "M_t, S_t" 0.1 > v9_seeded_normal_MtSt.txt     (another pair, wider tolerance: the test stays exact)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import v9_lib as L                                                   # noqa: E402

EPS = {"normal": 0.05, "uniform": 0.025}


def main(dist, millions, pair="M_t, S_{t-1}", eps=None, K=8, block=20_000):
    from runner_pairs_one_age import resample
    tgs = [t for t in L.targets(dist) if t["pair"] == pair]
    eps = float(eps or EPS[dist])
    with Pool(10) as pool:
        parts = pool.map(L.scan, [(500_000 + i, 1_000_000, dist, tgs, eps) for i in range(millions)], chunksize=1)
    rng = np.random.default_rng(123)
    print(f"######## inputs iid {dist}; {millions} million fresh natural states (new seeds), tolerance {eps}, K = {K} ########")
    print("| target | step | n natural | mean y, natural | mean y, fresh | z (y) | z (y^2) | p(t) | p(free age) | p(case) |\n|---|---|---|---|---|---|---|---|---|---|")
    for j, tg in enumerate(tgs):
        X = np.concatenate([p[j][0] for p in parts]); t = np.concatenate([p[j][1] for p in parts])
        q = L.quantities(X, t); nat = L.summary(X, t, tg); n = len(t)
        for fix_t in (False, True):
            ys, cnt = [], {k: np.zeros(len(nat[k]), int) for k in ("t", "age", "case")}
            for i in range(0, n, block):
                Xr, tr = resample(rng, {k: v[i:i + block] for k, v in q.items()}, K, tg["pair"], dist, tg["which"], fix_t)
                fr = L.summary(Xr.reshape(-1, 10), tr.ravel(), tg)
                ys.append(fr["y"].reshape(-1, K))
                for k in cnt:
                    cnt[k] += fr[k]
            y = np.concatenate(ys)
            d1, d2 = y.mean(1) - nat["y"], (y ** 2).mean(1) - nat["y"] ** 2
            z1, z2 = (d.mean() / (d.std() / np.sqrt(n)) for d in (d1, d2))
            print(f"| {L.name(tg)} | {'fixed' if fix_t else 'free'} | {n:,} | {nat['mean']:.4f} | {y.mean():.4f} | {z1:+.2f} | {z2:+.2f} | "
                  + " | ".join(f"{L.chi_p(nat[k], cnt[k]):.3f}" for k in ("t", "age", "case")) + " |", flush=True)
    print("note: the chi-square p-values treat the K fresh states of one natural state as independent of each other and of the natural sample; "
          "they share the fixed quantities, so these p-values are approximate.")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:5])
