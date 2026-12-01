"""Step 5: how much is lost by being linear in (Mp+, S+) within a cell?  Free per-cell fits with richer value
features (fit seed 3, validation seed 4, bench).  Best possible on the bench: 3.49%.
Run:  python -B f5_values.py > f5_values.txt
"""
import numpy as np

from common_f import P, bench, load
from cstats import free_cells, left, stats

d3, d4 = load()
b = bench()
N = lambda a: np.minimum(a, 0.0)
eps = 1e-3
feats = {
    "Mp+, S+": lambda q: np.column_stack([P(q["Mp"]), P(q["S"])]),
    "Mp+, S+, 1": lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), np.ones(len(q["S"]))]),
    "Mp+, S+, Mp-, S-": lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), N(q["Mp"]), N(q["S"])]),
    "Mp+, S+, Mp-, S-, 1": lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), N(q["Mp"]), N(q["S"]), np.ones(len(q["S"]))]),
    "Mp+, S+, S+^2/Mp+": lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), P(q["S"]) ** 2 / np.maximum(P(q["Mp"]), eps)]),
    "Mp+, S+, (Mp+ - S+)^2/Mp+": lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), (P(q["Mp"]) - P(q["S"])) ** 2 / np.maximum(P(q["Mp"]), eps)]),
    "Mp+, S+, Mp+^2, S+^2, Mp+S+": lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), P(q["Mp"]) ** 2, P(q["S"]) ** 2, P(q["Mp"]) * P(q["S"])]),
    "quadratic + negative parts + 1": lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), P(q["Mp"]) ** 2, P(q["S"]) ** 2, P(q["Mp"]) * P(q["S"]),
                                                                  N(q["Mp"]), N(q["S"]), np.ones(len(q["S"]))]),
}
print("free per-cell fits: variance left (share of Var(y)); fit seed 3 | validation seed 4 | bench")
for name, f in feats.items():
    S3, S4, SB = stats(d3, f), stats(d4, f), stats(b, f, target="m_ages")
    W = free_cells(S3, ridge=1e-6)
    print(f"  {name:34s} k/cell {S3['b'].shape[1]}:  fit {left(W, S3):.4%}  val {left(W, S4):.4%}  bench {left(W, SB):.4%}")
