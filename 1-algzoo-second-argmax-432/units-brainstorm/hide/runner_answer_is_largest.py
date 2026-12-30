"""Runner, 2026-12-30. Is the network's running answer the input with the largest remembered value, and is that the true runner-up?
Natural N(0,1) sequences, S > 0.2 M; old inputs ranked by their score if the next input is 0 (same order as the remembered values
while the slope is common).  Output: runner_answer_is_largest.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us, out = U[::-1], []
for t in (4, 6, 8):
    X = sample(100_000, seed=1380 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    top = np.sort(X, 1); k = top[:, -2] > 0.2 * top[:, -1]; y = np.argsort(X, 1)[:, -2]
    now = t - 1 - (h @ Us.T)[:, :t].argmax(1)
    best = t - 1 - (np.maximum(h @ W.T, 0) @ Us.T)[:, 1:t + 1].argmax(1)
    out.append(f"{t} inputs read, n = {k.sum():,}: largest remembered value = running answer {np.mean((best == now)[k]):.3f};  = true runner-up {np.mean((best == y)[k]):.3f};  running answer right {np.mean((now == y)[k]):.3f}")
print("\n".join(out)); (HERE / "runner_answer_is_largest.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
