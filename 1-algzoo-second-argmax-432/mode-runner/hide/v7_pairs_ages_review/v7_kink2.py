"""Second look at the kink target: uniform inputs, (M_{t-1}, S_t) = (0.6, s) at ages (1, 3), s in thin bins around 0.

In each bin of S_t: natural states with these ages, M_{t-1} within 0.04 of 0.6 and S_t in the bin (y corrected to
M_{t-1} = 0.6 with the slope fitted in the bin), against the lead's resample() at M_{t-1} = 0.6 and S_t = centre of the bin.
If the sampler is right the two agree in every bin, whatever the shape of y around S_t = 0.

Run:  python -B v7_kink2.py > v7_kink2.txt       (about 2 min)
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402
from v7_kink import TG, worker                                        # noqa: E402

EDGES = [-0.04, -0.02, -0.01, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.01, 0.02, 0.04]


def main(workers=14, n_chunks=50):
    sys.path.insert(0, str(L.HERE.parent))
    import runner_pairs_ages as lead
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(worker, [(s, n_chunks) for s in np.random.SeedSequence(607).spawn(workers)]))
    X = np.concatenate([p[0] for p in parts]); t = np.concatenate([p[1] for p in parts])
    d, y = L.desc(X, t), L.y_age(X)
    print(f"uniform inputs, {workers * n_chunks} million natural states; (M_(t-1), S_t) = (0.6, s), ages (1, 3)")
    print("| S_t in | n natural | natural: mean y at M_(t-1) = 0.6 and the centre of the bin | sd of y (residual) | resample at the centre: mean y | sd y | z of the mean | z of the sd |")
    print("|---|---|---|---|---|---|---|---|")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        g = (d["S"] >= lo) & (d["S"] < hi); c = (lo + hi) / 2
        Z = np.column_stack([np.ones(g.sum()), d["Mp"][g] - 0.6, d["S"][g] - c])
        b = np.linalg.lstsq(Z, y[g], rcond=None)[0]; res = y[g] - Z @ b
        se = np.sqrt(np.linalg.inv(Z.T @ Z)[0, 0]) * res.std()
        with np.errstate(all="ignore"):
            Xr, tr = lead.resample(np.random.default_rng(3), L.one_row(dict(TG, vS=c)), 200_000, TG["pair"], "uniform", False)
        yr = L.y_age(Xr[0])
        print(f"| {lo} .. {hi} | {g.sum():,} | {b[0]:.4f} ± {se:.4f} | {res.std():.4f} | {yr.mean():.4f} ± {yr.std() / np.sqrt(len(yr)):.4f} | {yr.std():.4f} "
              f"| {(yr.mean() - b[0]) / np.hypot(se, yr.std() / np.sqrt(len(yr))):+.2f} | {(yr.std() - res.std()) / (res.std() / np.sqrt(2 * g.sum())):+.2f} |", flush=True)
    print("resample at exactly S_t = 0 and next to it (mean y, sd y): " + "; ".join(
        f"s = {c}: {yy.mean():.4f}, {yy.std():.4f}" for c in (-0.001, -1e-6, 0.0, 1e-6, 0.001)
        for yy in [L.y_age(lead.resample(np.random.default_rng(3), L.one_row(dict(TG, vS=c)), 200_000, TG["pair"], "uniform", False)[0][0])]))


if __name__ == "__main__":
    main()
