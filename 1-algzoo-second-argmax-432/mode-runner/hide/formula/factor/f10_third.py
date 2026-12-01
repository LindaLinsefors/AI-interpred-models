"""Step 10 (diagnosis, not a formula): why the S+ coefficient follows a cosine in e.  Per cell, regress y on Mp+, S+
and T+ (T = third largest of x_0..x_t, not one of the four quantities).  If the clock term measures how strongly the
event that made the current pair overwrote the runner coordinate, T's coefficient should be large where B is small.
Run:  python -B f10_third.py > f10_third.txt
"""
import numpy as np

from common_f import P, load
from cstats import CV, free_cells, left, stats
from diag_tools import table

d3, d4 = load()
feat2 = lambda q: np.column_stack([P(q["Mp"]), P(q["S"])])
feat3 = lambda q: np.column_stack([P(q["Mp"]), P(q["S"]), P(q["T"])])
S3, S4 = stats(d3, feat3), stats(d4, feat3)
W = free_cells(S3, ridge=1e-6)
W2_ = free_cells(stats(d3, feat2))
print(f"free cells with T+ added: val {left(W, S4):.4%}  (without T+: {left(W2_, stats(d4, feat2)):.4%})")
np.set_printoptions(precision=2, suppress=True)
for conf in ("after", "before"):
    for j, nm in ((0, "A (Mp+)"), (1, "B (S+)"), (2, "C (T+)")):
        print(f"\n{conf}: {nm}, rows e = 1..9, columns m = 0..8")
        print(table(W[:, j], conf))
print("\ndiag: A+B (Mp+ = S+) and C (T+) by e = aMp")
print(table(W[:, 0] + W[:, 1], "diag"))
print(table(W[:, 2], "diag"))
