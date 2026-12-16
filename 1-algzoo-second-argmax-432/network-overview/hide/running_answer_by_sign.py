"""Juniper, 2026-12-14.  Linda's question on section 2: how often is the running answer right when S_t is not positive?

At every step t the scores U h_t are read, the largest one among the entries of the inputs so far (x_0..x_t) is taken
as the answer, and compared with the position of the runner-up so far.  Split by the signs of M_t and S_t.
(Over all ten entries the question is not well posed before the last step: the unseen positions count as zeros, which
are larger than a negative runner-up.)
Output: running_answer_by_sign.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                  # noqa: E402

rng = np.random.default_rng(1231)
n = 400_000
X = rng.standard_normal((n, 10))
h = np.zeros((n, 16))
out = ["share of states in which the largest score among the inputs so far is on the runner-up so far (seed 1231, 400,000 sequences)",
       "t | S_t > 0: share of states, right | M_t > 0, S_t < 0: share, right | M_t < 0: share, right | chance"]
for t in range(10):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    if t == 0:
        continue
    o = np.argsort(X[:, :t + 1], 1)
    pS = o[:, -2]; M = X[np.arange(n), o[:, -1]]; S = X[np.arange(n), pS]
    s = h @ U.T
    s[:, :9 - t] = -np.inf
    right = np.argmax(s, 1) == 9 - (t - pS)
    out.append(f"{t} | " + " | ".join(f"{g.mean():.3f} {right[g].mean():.3f}" for g in (S > 0, (M > 0) & (S < 0), M < 0)) + f" | {1 / (t + 1):.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "running_answer_by_sign.txt").write_text(txt + "\n", encoding="utf-8")
