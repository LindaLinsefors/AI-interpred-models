"""Row-level check of two results (no cell statistics): case (0,>1) k = 1 and case (0,1) k = 2 (eigenvalues only)."""
import sys
import numpy as np
sys.dont_write_bytecode = True
from cellfit import load

def run(case, cols_fn):
    V, A, y = load("fit", case); X = cols_fn(V, A); b = np.linalg.lstsq(X, y, rcond=None)[0]
    V, A, y = load("test", case); X = cols_fn(V, A); r = y - X @ b
    print(case, np.round(b, 4), f"test {np.mean(r ** 2) / np.var(y):.4%}, n {len(y)}")

# VALS = M, Mp, Mpp, S, Sp, Spp, x0, x1 ; AGES = aM, aS, aMp, aSp, aMpp, aSpp
run(1, lambda V, A: (0.9 ** A[:, 1] * np.maximum(V[:, 1], 0))[:, None])
run(1, lambda V, A: (0.97349 ** A[:, 1] * np.maximum(V[:, 3], 0))[:, None])
run(0, lambda V, A: np.column_stack([0.951 ** A[:, 5] * 0.951 ** np.abs(A[:, 3] - A[:, 5]) * np.maximum(V[:, 5], 0),
                                     0.951 ** A[:, 3] * np.maximum(V[:, 7], 0)]))
