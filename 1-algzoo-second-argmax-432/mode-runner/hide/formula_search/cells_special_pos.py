"""Special cases, S_t > 0: floor of formulas linear in the value parts, with free coefficients per age cell.

Cell = the six ages (of M_t, S_t, M_{t-1}, S_{t-1}, M_{t-2}, S_{t-2}); value parts = v+ and v- of the eight allowed
values (those six, x_t, x_{t-1}); least squares per cell (lstsq, so coinciding values cost nothing).  If this floor is
close to the best possible (best_possible_pos.txt), what a short formula lacks is age functions; if it is far above,
zeta depends on the values nonlinearly within a cell (e.g. through [x_t - threshold]+ writes).
Also the same with the main case's two ages only as cells, to see how much the extra ages matter.
Output: cells_special_pos.txt.   Run: python -B cells_special_pos.py [n_millions]   (default 8)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import CASES, natural, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w           # noqa: E402

VALS = ["M", "S", "Mp", "Sp", "Mpp", "Spp", "x0", "x1"]
AGES = ["aM", "aS", "aMp", "aSp", "aMpp", "aSpp"]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    stats = {}                                           # (case, kind, cell) -> [G, b, yy, n, sy]
    for s in np.random.SeedSequence(43).spawn(n):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = quantities(X, t)
        for c in range(6):
            m = (q["case"] == c) & (q["S"] > 0)
            A = np.column_stack([f(q[v][m]) for v in VALS for f in (lambda z: np.maximum(z, 0), lambda z: np.minimum(z, 0))])
            yc = y[m]
            for kind, ages in (("six ages", AGES), ("two ages", AGES[:2])):
                key = np.zeros(m.sum(), np.int64)
                for a in ages:
                    key = key * 10 + q[a][m]
                for cell in np.unique(key):
                    k = key == cell
                    st = stats.setdefault((c, kind, int(cell)), [np.zeros((16, 16)), np.zeros(16), 0.0, 0, 0.0])
                    st[0] += A[k].T @ A[k]; st[1] += A[k].T @ yc[k]; st[2] += yc[k] @ yc[k]; st[3] += k.sum(); st[4] += yc[k].sum()
    out = [f"{n} million natural states, S_t > 0; floor = variance left within the case by a fit linear in the 16 value parts"
           " with free coefficients per cell", "", "| case | states | cells (six ages) | floor, six ages | cells (two ages) | floor, two ages |",
           "|---|---|---|---|---|---|"]
    for c in range(6):
        row = [CASES[c]]
        for kind in ("six ages", "two ages"):
            cells = [v for (cc, kk, _), v in stats.items() if cc == c and kk == kind]
            rss = yy = sy = nn = 0.0
            for G, b, y2, k, sk in cells:
                beta = np.linalg.lstsq(G, b, rcond=1e-10)[0]
                rss += y2 - beta @ b; yy += y2; sy += sk; nn += k
            if kind == "six ages":
                row.append(f"{int(nn):,}")
            row += [str(len(cells)), f"{rss / (yy - sy ** 2 / nn):.3%}"]
        out.append("| " + " | ".join(row) + " |")
    out += ["", "six-age cells, value parts restricted: only M_t, S_t; and all but one value (drop-one)", "",
            "| case | only M_t, S_t | M_t, S_t, S_{t-2} | " + " | ".join(f"without {v}" for v in VALS) + " |", "|---" * (len(VALS) + 3) + "|"]
    for c in range(6):
        cells = [v for (cc, kk, _), v in stats.items() if cc == c and kk == "six ages"]

        def floor(keep):
            idx = [2 * i + j for i, v in enumerate(VALS) if v in keep for j in (0, 1)]
            rss = yy = sy = nn = 0.0
            for G, b, y2, k, sk in cells:
                Gs, bs = G[np.ix_(idx, idx)], b[idx]
                beta = np.linalg.lstsq(Gs, bs, rcond=1e-10)[0]
                rss += y2 - beta @ bs; yy += y2; sy += sk; nn += k
            return rss / (yy - sy ** 2 / nn)
        row = [CASES[c], f"{floor({'M', 'S'}):.3%}", f"{floor({'M', 'S', 'Spp'}):.3%}"] + [f"{floor(set(VALS) - {v}):.3%}" for v in VALS]
        out.append("| " + " | ".join(row) + " |")
    (HERE / "cells_special_pos.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
