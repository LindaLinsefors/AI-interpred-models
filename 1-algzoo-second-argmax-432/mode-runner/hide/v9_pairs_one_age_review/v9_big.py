"""High-power test of the mean of y: does resample() shift y at all?

Several runs with 3 million states showed z of +2.5 for mean(y fresh) - mean(y natural) in the rows with S_{t-1}
(runs of one natural sample are correlated, so this is one fluctuation per sample, but it came up more than once).
Here: N million natural states, ONE fresh state each, for all eight combinations (t free and t fixed);
d = y_fresh - y_natural has mean 0 if resample is exact.  z overall, and chi-square of the z per fixed age and per
case of the natural state (strata by the natural state's case are legitimate only for the overall sum, so the
case split is printed for information; the age split is a function of the fixed quantities and is exact).

Run:  python -B v9_big.py normal 16 > v9_big_normal.txt
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import v9_lib as L                                                   # noqa: E402


def work(args):
    seed, n, dist = args
    from runner_pairs_one_age import resample
    rng = np.random.default_rng(seed)
    X, t = L.natural(rng, n, dist)
    q = L.quantities(X, t); yn = L.y_of(X)
    out = {}
    for pair, which in L.COMBOS:
        kM, kaM, kS, kaS = L.KEYS[pair]
        age = q[kaM if which == "M" else kaS]
        for fix_t in (False, True):
            yf = np.empty(n)
            for i in range(0, n, 250_000):
                Xr, _ = resample(rng, {k: v[i:i + 250_000] for k, v in q.items()}, 1, pair, dist, which, fix_t)
                yf[i:i + 250_000] = L.y_of(Xr[:, 0])
            d = yf - yn
            out[pair, which, fix_t] = np.array([[np.bincount(age, w, minlength=10) for w in (np.ones(n), d, d ** 2)],
                                                [np.bincount(q["case"], w, minlength=10) for w in (np.ones(n), d, d ** 2)]])
    return out


def main(dist, millions):
    with Pool(16) as pool:
        parts = pool.map(work, [(900_000 + i, 1_000_000, dist) for i in range(millions)], chunksize=1)
    print(f"######## inputs iid {dist}; {millions} million natural states, one fresh state each; d = y fresh - y natural ########")
    print("| pair | fixed | mean d | s.e. | z | per fixed age: largest abs z, p of the sum of z^2 | z where x_t is below S_{t-1} | new runner-up | new maximum |\n|---|---|---|---|---|---|---|---|---|")
    zs = []
    for key in parts[0]:
        S = sum(p[key] for p in parts)
        n, s1, s2 = S[0].sum(1)
        se = np.sqrt((s2 / n - (s1 / n) ** 2) / n)
        zz = []
        for part in S:
            ok = part[0] > 1000
            m = part[1][ok] / part[0][ok]
            zz.append(m / np.sqrt((part[2][ok] / part[0][ok] - m ** 2) / part[0][ok]))
        pair, which, fix_t = key
        zs.append(s1 / n / se)
        print(f"| {pair} | age of {pair.split(', ')[which == 'S']}{' and t' if fix_t else ''} | {s1 / n:+.5f} | {se:.5f} | {zs[-1]:+.2f} | "
              f"{np.abs(zz[0]).max():.2f}, p {chi2.sf((zz[0] ** 2).sum(), len(zz[0])):.3f} | " + " | ".join(f"{v:+.2f}" for v in zz[1]) + " |")
    print(f"largest abs z over all states: {np.abs(zs).max():.2f} (the 16 rows share the natural states, so their z are positively correlated)")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
