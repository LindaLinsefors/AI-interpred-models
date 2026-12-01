"""Exploration: values-only fits, then linear fits of y on M_{t-1}+ and S_t+ in every cell of the two ages."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata import bench, data, report     # noqa: E402

P = lambda a: np.maximum(a, 0)
d, b = data(2_000_000, 1), bench()
print(f"train: {len(d['y']):,} states, Var(y) = {d['y'].var():.4f};  bench: {len(b['y']):,} states")


def lsq(cols, y):
    X = np.column_stack(cols)
    return np.linalg.lstsq(X, y, rcond=None)[0]


# ---- values only
eq = lambda q: q["aS"] == q["aMp"]          # S_t = M_{t-1}: also visible from the values (exact equality)
c1 = lsq([P(d["Mp"]), P(d["S"])], d["y"])
report(c1[0] * P(b["Mp"]) + c1[1] * P(b["S"]), b, f"values: {c1[0]:.3f} Mp+ + {c1[1]:.3f} S+", "vals", by_config=False)
fs = {}
for name, cols in (("Mp+, S+", lambda q: [P(q["Mp"]), P(q["S"])]),
                   ("Mp+, S+, Mp-, S-, 1", lambda q: [P(q["Mp"]), P(q["S"]), np.minimum(q["Mp"], 0), np.minimum(q["S"], 0), np.ones(len(q["S"]))])):
    pred = np.zeros(len(b["y"]))
    for piece in (True, False):
        g, gb = eq(d) == piece, eq(b) == piece
        cc = lsq([c[g] for c in cols(d)], d["y"][g])
        pred[gb] = np.column_stack(cols({k: v[gb] for k, v in b.items() if np.ndim(v)})) @ cc
        print(f"   piece S_t {'=' if piece else '<'} M_(t-1): {name}: {np.round(cc, 3)}")
    report(pred, b, f"values, separately for S_t = M_(t-1) and S_t < M_(t-1): {name}", "vals", by_config=False)

# ---- cells of the two ages
A = np.full((10, 10), np.nan); B = A.copy(); N = np.zeros((10, 10), int)
pred = np.zeros(len(b["y"]))
for am in range(1, 10):
    for a_s in range(0, 10):
        g, gb = (d["aMp"] == am) & (d["aS"] == a_s), (b["aMp"] == am) & (b["aS"] == a_s)
        N[am, a_s] = g.sum()
        if g.sum() < 200:
            continue
        cols = [P(d["Mp"][g])] + ([] if am == a_s else [P(d["S"][g])])
        cc = lsq(cols, d["y"][g])
        A[am, a_s] = cc[0]; B[am, a_s] = cc[1] if am != a_s else np.nan
        pred[gb] = cc[0] * P(b["Mp"][gb]) + (0 if am == a_s else cc[1] * P(b["S"][gb]))
report(pred, b, "cell by cell: A(aMp, aS) Mp+ + B(aMp, aS) S+  (S_t = M_(t-1): A Mp+ only)")
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print("\nA: coefficient of Mp+ (rows: age of M_(t-1) = 1..9; columns: age of S_t = 0..9)")
print(A[1:])
print("\nB: coefficient of S+")
print(B[1:])
print("\nnumber of training states per cell")
print(N[1:])
np.savez(Path(__file__).resolve().parent / "explore_cells.npz", A=A, B=B, N=N)
