"""Main case, positive-only states (S_t > 0): free coefficients per age cell, and the collapse test (Juniper, 12-10).

In each cell (a(M_t), a(S_t)), both ages >= 2, fit zeta_runner / w_4 = c_M M_t + c_S S_t (least squares, no
intercept). Then write a_new = min of the two ages, a_old = max, e = a_old - a_new, and divide the coefficients by
0.9735^a_new: if zeta = 0.9735^a_new * f(e, values), the divided coefficients depend on e only, the same for every
a_new. Split by which input is older (S older = the old maximum was overtaken; M older = a new runner-up).
Output: cells_pos.txt.   Run: python -B cells_pos.py [n_millions]   (default 8; about 2 min per million)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import natural, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w           # noqa: E402

R = 0.97349


def collect(n_million):
    stats = {}                                          # (aM, aS) -> [G (2x2), b (2), yy, n]
    for s in np.random.SeedSequence(41).spawn(n_million):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = quantities(X, t)
        m = (q["case"] == 6) & (q["S"] > 0)
        A = np.column_stack([q["M"][m], q["S"][m]]); yy = y[m]
        cells = q["aM"][m] * 10 + q["aS"][m]
        for c in np.unique(cells):
            k = cells == c; Ak, yk = A[k], yy[k]
            st = stats.setdefault((int(c) // 10, int(c) % 10), [np.zeros((2, 2)), np.zeros(2), 0.0, 0, 0.0])
            st[0] += Ak.T @ Ak; st[1] += Ak.T @ yk; st[2] += yk @ yk; st[3] += len(yk); st[4] += yk.sum()
    return stats


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    stats = collect(n)
    rss = tot = sy = nn = 0.0
    rows = []
    for (aM, aS), (G, b, yy, k, sk) in sorted(stats.items()):
        beta = np.linalg.solve(G, b)
        rss += yy - beta @ b; tot += yy; nn += k; sy += sk
        an, ao = min(aM, aS), max(aM, aS)
        rows.append((aM, aS, an, ao - an, "S older" if aS > aM else "M older", k, beta[0], beta[1]))
    out = [f"main case, S_t > 0, {n} million natural states; {int(nn):,} states in {len(rows)} cells",
           f"floor (free c_M, c_S per cell, 112 numbers): variance left within the case {rss / (tot - sy ** 2 / nn):.3%}", "",
           "cell (a(M_t), a(S_t)) | a_new | e | which is older | states | c_M | c_S | c_M / 0.9735^a_new | c_S / 0.9735^a_new"]
    for aM, aS, an, e, which, k, cM, cS in rows:
        out.append(f"({aM},{aS}) | {an} | {e} | {which} | {k:,} | {cM:.3f} | {cS:.3f} | {cM / R ** an:.3f} | {cS / R ** an:.3f}")
    out += ["", "collapse test: c / 0.9735^a_new against e, one column per a_new (spread across a column = failure of the factorisation)"]
    for which in ("S older", "M older"):
        for j, lab in ((6, "c_M"), (7, "c_S")):
            out.append(f"-- {which}, {lab} / 0.9735^a_new; rows e = 1..7, columns a_new = 2..8")
            for e in range(1, 8):
                cells = {r[2]: r[j] / R ** r[2] for r in rows if r[3] == e and r[4] == which}
                out.append(f"e={e}: " + "  ".join(f"{cells[a]:6.2f}" if a in cells else "     -" for a in range(2, 9)))
    (HERE / "cells_pos.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
