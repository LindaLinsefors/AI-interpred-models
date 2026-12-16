"""Q3 of formula_pareto.md: are the checkers' freely fitted rates more than interpolation over a few ages?

For each of the checkers' free-rate formulas (notes/verify_beat-special-B.md; all states, as in their runs) compare:
  (a) their formula, refitted here: the rates and frequencies as they reported them, linear coefficients refitted;
  (b) the same value parts, each multiplied by a FREE TABLE over the same age (one number per age value).
(b) contains (a). If (b) is barely better, the free-rate terms are an interpolation of that table; the rates then
describe the table's shape, not necessarily a rate in the network.  Then the transfer test: fit (a)'s linear
coefficients and the table (b) on N(0,1) inputs, and score both on Unif(-1, 1) inputs refitted (shape kept) vs fixed.
Output: free_rates_vs_tables.txt.   Run: python -B free_rates_vs_tables.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import AGE, CASES, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w           # noqa: E402

P = lambda v: np.maximum(v, 0)
DEG = np.pi / 180
# (case, label, terms); a term = (value, age, function of the age) and the checker's left-over share for reference
FORMULAS = [
    (3, "(1,>1) k=2, checker 4.013%", [("S", "aS", lambda a: 0.9983 ** a * np.cos(16.76 * DEG * a - 39.3 * DEG)),
                                      ("Spp", "aS", lambda a: a * 0.84 ** (-a))]),
    (4, "(>1,0) k=1, checker 21.057%", [("S", "aM", lambda a: a * 0.80 ** a)]),
]


def states(rng, n, dist):
    t = rng.integers(2, 10, n)
    Z = rng.standard_normal((n, 10)) if dist == "normal" else rng.uniform(-1, 1, (n, 10))
    return np.where(AGE <= t[:, None], Z, 0.0), t


def design(q, m, terms, table):
    cols = []
    for v, a, f in terms:
        val, age = P(q[v][m]), q[a][m]
        if table:
            cols += [val * (age == k) for k in range(10)]
        else:
            cols.append(val * f(age))
    A = np.column_stack(cols)
    return A[:, np.abs(A).sum(0) > 0] if table else A


def left(A, y, beta=None):
    if beta is None:
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
    return ((y - A @ beta) ** 2).mean() / y.var(), beta


def main():
    rng = np.random.default_rng(11)
    data = {}
    for dist in ("normal", "uniform"):
        X, t = states(rng, 4_000_000, dist)
        data[dist] = (quantities(X, t), y_final(X, W, w, np.array(ORD), L))
    out = ["all states (no positive filter, as in the checkers' runs); variance left within the case; 4M states per distribution", ""]
    for c, label, terms in FORMULAS:
        out.append(f"-- {label}")
        res = {}
        for table in (False, True):
            qn, yn = data["normal"]; mn = qn["case"] == c
            An = design(qn, mn, terms, table)
            ln, beta = left(An, yn[mn])
            qu, yu = data["uniform"]; mu = qu["case"] == c
            Au = design(qu, mu, terms, table)
            same_cols = Au.shape[1] == An.shape[1]
            lu_refit, _ = left(Au, yu[mu])
            lu_fixed = left(Au, yu[mu], beta)[0] if same_cols else float("nan")
            name = "free table per age" if table else "checker's rates, coefficients refitted"
            out.append(f"   {name}: {An.shape[1]} numbers; N(0,1) {ln:.3%}; uniform refitted {lu_refit:.3%}, "
                       f"uniform with N(0,1) coefficients {lu_fixed:.3%}")
            res[table] = beta
        out.append(f"   table coefficients (N(0,1)): " + " ".join(f"{b:.2f}" for b in res[True]))
    (HERE / "free_rates_vs_tables.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
