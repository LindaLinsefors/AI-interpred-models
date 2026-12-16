"""Main case, S_t > 0: how much of the free per-cell fit (cells_pos.py) survives the factorisation
    zeta / w_4 ~= r_M^a_new f_M(e, o) M_t + r_S^a_new f_S(e, o) S_t,
a_new = min of the two ages, e = |a(M_t) - a(S_t)|, o = which input is older (2 values): 28 free f's plus the rates.
Rates: both 0.9735 (the runner eigenvalue), one shared fitted rate, or separate fitted rates for M and S.
Also: the same without splitting by o (14 f's).  Output: factor_pos.txt.   Run: python -B factor_pos.py [n_millions]
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cells_pos import collect  # noqa: E402


def fit(stats, rM, rS, split=True):
    """RSS of the factorised model with fixed rates; returns (rss, f per group)."""
    groups = {}
    for (aM, aS), (G, b, yy, k, sk) in stats.items():
        an, e = min(aM, aS), abs(aM - aS)
        key = (e, aS > aM) if split else e
        d = np.array([rM ** an, rS ** an])
        g = groups.setdefault(key, [np.zeros((2, 2)), np.zeros(2), 0.0])
        g[0] += d[:, None] * G * d[None, :]; g[1] += d * b; g[2] += yy
    rss, f = 0.0, {}
    for key, (G, b, yy) in groups.items():
        beta = np.linalg.solve(G, b)
        rss += yy - beta @ b; f[key] = beta
    return rss, f


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    stats = collect(n)
    yy = sum(s[2] for s in stats.values()); sy = sum(s[4] for s in stats.values()); nn = sum(s[3] for s in stats.values())
    var_n = yy - sy ** 2 / nn
    free = sum(s[2] - np.linalg.solve(s[0], s[1]) @ s[1] for s in stats.values())
    out = [f"main case, S_t > 0, {n} million natural states ({int(nn):,} in the case); shares of the within-case variance",
           f"free (c_M, c_S) per cell (112 numbers): {free / var_n:.3%}"]
    grid = np.round(np.arange(0.900, 1.0601, 0.0025), 4)
    for split in (True, False):
        ng = 28 if split else 14
        lab = "split by which is older" if split else "not split by which is older"
        r0, _ = fit(stats, 0.97349, 0.97349, split)
        sh = min(grid, key=lambda r: fit(stats, r, r, split)[0])
        (bm, bs) = min(((a, b) for a in grid for b in grid), key=lambda ab: fit(stats, *ab, split)[0])
        out += [f"-- {lab} ({ng} f's)",
                f"   rates 0.9735 (eigenvalue): {r0 / var_n:.3%}",
                f"   one shared fitted rate {sh:.4f}: {fit(stats, sh, sh, split)[0] / var_n:.3%}",
                f"   fitted r_M = {bm:.4f}, r_S = {bs:.4f}: {fit(stats, bm, bs, split)[0] / var_n:.3%}"]
    _, f = fit(stats, 0.97349, 0.97349, True)
    out += ["", "f(e, o) at rates 0.9735, split: e | M older: f_M f_S | S older: f_M f_S"]
    for e in range(1, 8):
        a, b = f.get((e, False)), f.get((e, True))
        out.append(f"{e} | {a[0]:.3f} {a[1]:.3f} | " + (f"{b[0]:.3f} {b[1]:.3f}" if b is not None else "-"))
    (HERE / "factor_pos.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
