"""Two more rows for section 4 of formula_M_t_S_t.md: the values with the case "x_t a new maximum" (aM = 0)
separate, and e with a free phase.  Fit seed 1, score on both test sets.
Run:  python -B extra_rows_mt.py > extra_rows_mt.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_mt import bench, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)


def design(q, kind):
    new = (q["aM"] == 0).astype(float)
    M, S = P(q["M"]), P(q["S"])
    e = np.abs(q["aS"] - q["aM"]).astype(float)
    cols = [(1 - new) * M, (1 - new) * S, new * S]
    if kind == "e phase":
        cols += [S * np.cos(W * e), S * np.sin(W * e)]
    return np.column_stack(cols)


d = data(2_000_000, 1)
for kind in ("values, new maximum separate", "e phase"):
    c = np.linalg.lstsq(design(d, kind), d["y"], rcond=None)[0]
    print(f"{kind}: {len(c)} fitted numbers {np.round(c, 2)}")
    for seed in (2, 5):
        v, r, _ = scores(design(bench(seed), kind) @ np.round(c, 2), bench(seed))
        print(f"   seed {seed}: left {v:.2%}, scale-free {r:.2%}")
