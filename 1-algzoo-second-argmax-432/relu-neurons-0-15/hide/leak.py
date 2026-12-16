"""Juniper, 2026-12-15. Is the ReLU of neuron 0 (or 15) a cap or a switch?  (open question 2 of ../report.md)

Replace the neuron's ReLU at every step by h = pre for pre > 0 and h = alpha * pre for pre < 0.
alpha = 0 is the network, alpha = 1 the identity (Runner's relu_identity.txt), alpha < 0 pushes the neuron above zero
where the network holds it at zero.  Scale-equivariant, unlike a floor at a fixed level.

PREDICTION, written before running (2026-12-15 15:40): accuracy falls steadily as alpha goes from 0 to 1 for both
neurons (no jump near 0), and alpha = -0.25 costs less than 1 point for both (zero is close to the best value).

Output: ../leak.txt.   Run: python -B leak.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                               # noqa: E402

N = 500_000
X = sample(N, seed=1236)
pS = np.argsort(X, 1)[:, -2]
ALPHAS = [-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 0.75, 1]
out = [f"N(0,1), {N} sequences, seed 1236.  Accuracy with h = alpha * pre where the neuron's pre-activation is negative.",
       "alpha    " + " ".join(f"{a:+6.2f}" for a in ALPHAS)]
for n in (0, 15, 11, 10):
    row = []
    for a in ALPHAS:
        h = np.zeros((N, 16))
        for t in range(10):
            z = X[:, t, None] * w + h @ W.T
            h = np.maximum(z, 0)
            h[:, n] = np.where(z[:, n] > 0, z[:, n], a * z[:, n])
        row.append(np.mean((h @ U.T).argmax(1) == pS))
    out.append(f"neuron {n:2d} " + " ".join(f"{v:6.3f}" for v in row))
(HERE.parent / "leak.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
