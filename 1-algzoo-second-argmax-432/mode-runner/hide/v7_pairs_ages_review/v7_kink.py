"""The one target where the brute force disagreed: uniform inputs, (M_{t-1}, S_t) = (0.6, 0.0) at ages (1, 3).

S_t = 0 is a kink of y (the network holds a runner-up below 0 as about 0), so a window around 0 mixes two slopes and the
local linear fit of v7_brute.py is biased.  Here the natural states of the window are fitted separately on the two sides
of S_t = 0; both fits are read at the target.  y is continuous, so both must give what resample() gives at the target.

Run:  python -B v7_kink.py > v7_kink.txt       (about 2 min)
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402

TG = dict(pair="M_{t-1}, S_t", vM=0.6, aM=1, vS=0.0, aS=3)
DELTA = 0.04


def worker(args):
    seed, n_chunks = args
    rng, keep = np.random.default_rng(seed), []
    for _ in range(n_chunks):
        X, t = L.natural(rng, 1_000_000, "uniform")
        g = L.target_mask(L.desc(X, t), TG, DELTA)
        keep.append((X[g], t[g]))
    return np.concatenate([a for a, _ in keep]), np.concatenate([b for _, b in keep])


def main(workers=14, n_chunks=50):
    sys.path.insert(0, str(L.HERE.parent))
    import runner_pairs_ages as lead
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(worker, [(s, n_chunks) for s in np.random.SeedSequence(606).spawn(workers)]))
    X = np.concatenate([p[0] for p in parts]); t = np.concatenate([p[1] for p in parts])
    d, y = L.desc(X, t), L.y_age(X)
    with np.errstate(all="ignore"):
        Xr, tr = lead.resample(np.random.default_rng(1), L.one_row(TG), 300_000, TG["pair"], "uniform", False)
    yr = L.y_age(Xr[0])
    print(f"uniform inputs, {workers * n_chunks} million natural states; target (M_(t-1), S_t) = (0.6, 0.0), ages (1, 3); {len(y):,} states within {DELTA}")
    print(f"lead's resample at the target: mean y {yr.mean():.4f} ± {yr.std() / np.sqrt(len(yr)):.4f}, sd {yr.std():.4f}")
    print("| natural states used | n | mean y at the target (local linear) | residual sd |")
    print("|---|---|---|---|")
    for label, g in (("both sides, one fit (as in v7_brute.py)", np.ones(len(y), bool)), ("S_t > 0 only", d["S"] > 0), ("S_t < 0 only", d["S"] < 0)):
        for dl in (DELTA, DELTA / 2):
            gg = g & (np.abs(d["S"]) < dl) & (np.abs(d["Mp"] - TG["vM"]) < dl)
            Z = np.column_stack([np.ones(gg.sum()), d["Mp"][gg] - TG["vM"], d["S"][gg]])
            b = np.linalg.lstsq(Z, y[gg], rcond=None)[0]; res = y[gg] - Z @ b
            cov = np.linalg.inv(Z.T @ Z) * res.var()
            print(f"| {label}, within {dl} | {gg.sum():,} | {b[0]:.4f} ± {np.sqrt(cov[0, 0]):.4f} (slope in S_t {b[2]:.2f}) | {res.std():.4f} |")


if __name__ == "__main__":
    main()
