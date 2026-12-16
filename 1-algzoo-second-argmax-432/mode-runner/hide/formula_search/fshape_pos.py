"""Main case, S_t > 0: short forms for the event write f(e, o) of factor_pos.py.

Model: zeta / w_4 = 0.9735^a_new [ f_M(e, o) M_t + f_S(e, o) S_t ], a_new = min of the two ages, e = |a(M_t) - a(S_t)|,
o = which input is older.  Each f is written in a basis of functions of e (and o); all coefficients are fitted at once
from the per-cell sufficient statistics of cells_pos.collect.  Output: fshape_pos.txt.
Run: python -B fshape_pos.py [n_millions]
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cells_pos import collect  # noqa: E402

R, W = 0.97349, 42.75 * np.pi / 180


def fit(stats, basis_M, basis_S):
    """basis_X(e, older_is_S) -> list of floats; returns (share left, n numbers, coefficients)."""
    rows = []
    for (aM, aS), (G, b, yy, k, sk) in stats.items():
        e, o, d = abs(aM - aS), aS > aM, R ** min(aM, aS)
        gM, gS = np.array(basis_M(e, o), float), np.array(basis_S(e, o), float)
        D = np.zeros((2, len(gM) + len(gS)))
        D[0, :len(gM)] = d * gM; D[1, len(gM):] = d * gS
        rows.append((D, G, b, yy, k, sk))
    Gt = sum(D.T @ G @ D for D, G, *_ in rows); bt = sum(D.T @ b for D, _, b, *_ in rows)
    th = np.linalg.lstsq(Gt, bt, rcond=None)[0]
    yy = sum(r[3] for r in rows); nn = sum(r[4] for r in rows); sy = sum(r[5] for r in rows)
    return (yy - th @ bt) / (yy - sy ** 2 / nn), len(th), th


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    stats = collect(n)
    one = lambda e, o: [1.0]
    split1 = lambda e, o: [1.0 - o, float(o)]
    cosb = lambda e, o: [1.0, np.cos(W * e), np.sin(W * e)]
    cos_split = lambda e, o: [x * s for s in (1.0 - o, float(o)) for x in (1.0, np.cos(W * e), np.sin(W * e))]
    cos_split_e1 = lambda e, o: cos_split(e, o) + [float(e == 1)]
    table = lambda e, o: [float(e == k and o == oo) for k in range(1, 8) for oo in (False, True)]
    models = [
        ("constants: f_M, f_S (2 numbers)", one, one),
        ("constants split by o (4)", split1, split1),
        ("f_M constant, f_S = level + clock cosine in e (4)", one, cosb),
        ("f_M constant split by o, f_S = level + cosine split by o (8)", split1, cos_split),
        ("both level + cosine, split by o (12)", cos_split, cos_split),
        ("both level + cosine, split by o, + e = 1 term each (14)", cos_split_e1, cos_split_e1),
        ("free tables f(e, o) (28)", table, table),
    ]
    out = [f"main case, S_t > 0, {n} million natural states; share of the within-case variance left (best possible 1.493%)"]
    for name, bm, bs in models:
        s, k, th = fit(stats, bm, bs)
        out.append(f"{s:.3%}  {name}")
        if "(8)" in name or "(12)" in name:
            out.append("        coefficients: " + " ".join(f"{x:.3f}" for x in th))
    (HERE / "fshape_pos.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
