"""Linda, 2026-12-14: replace the ReLU of one neuron by the identity (that neuron keeps negative values; all others keep
their ReLU) and measure the accuracy of the final answer, argmax(U h_9) = position of the second-largest input.
Columns: N(0,1) inputs (the analysis distribution) and Unif(-1, 1) inputs (the training distribution), 2^20 sequences each.
Output: ../relu_identity.txt.   Run: python -B relu_identity.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                         # noqa: E402

GROUP = {1: "comparator", 6: "comparator", 7: "comparator", 8: "comparator", 4: "pulse", 5: "pulse", 9: "pulse"}


def run(X, lin=None):
    h = np.zeros((len(X), 16))
    for t in range(10):
        pre = X[:, t, None] * w + h @ W.T
        h = np.maximum(pre, 0)
        if lin is not None:
            h[:, lin] = pre[:, lin]
    return h


def accuracy(X, lin=None):
    return np.mean((run(X, lin) @ U.T).argmax(1) == np.argsort(X, 1)[:, -2])


rng = np.random.default_rng(1228)
N = 1 << 20
Xn = rng.standard_normal((N, 10)); Xu = rng.uniform(-1, 1, (N, 10))
out = ["Accuracy with the ReLU of one neuron replaced by the identity (2^20 sequences per column, seed 1228)",
       f"{'neuron':>6s} {'group':>10s} {'N(0,1)':>8s} {'Unif(-1,1)':>11s}",
       f"{'none':>6s} {'':>10s} {accuracy(Xn):8.4f} {accuracy(Xu):11.4f}"]
h = np.zeros((N, 16)); neg = np.zeros(16)
for t in range(10):
    pre = Xn[:, t, None] * w + h @ W.T
    neg += (pre < 0).mean(0) / 10
    h = np.maximum(pre, 0)
out[1] += f" {'ReLU clips, share of steps (N(0,1), untouched network)':>12s}"
for n in range(16):
    out.append(f"{n:6d} {GROUP.get(n, 'wave'):>10s} {accuracy(Xn, n):8.4f} {accuracy(Xu, n):11.4f} {neg[n]:8.3f}")
txt = "\n".join(out)
print(txt)
(HERE.parent / "relu_identity.txt").write_text(txt + "\n", encoding="utf-8")
