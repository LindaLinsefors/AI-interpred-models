"""Runner, 2026-12-30 (units brainstorm, round 2). Control: is cutting by HEIGHT special?

Split the positive part of an input sequence into two nonnegative sequences u + v = x^+, run both, add the states, compare
with the state of x^+.  Ways of splitting, each at the same average share:
  height   u = min(x, c), v = (x - c)^+            with c a random height below the maximum
  scale    u = x * xi_p, v = x * (1 - xi_p)        xi_p uniform, independent per input
  inputs   u = x on a random half of the inputs, v = the rest
  half     u = v = x / 2                            (0 by homogeneity: checks the code)
Measured: rms |h(u) + h(v) - h(x)| / rms |h(x)|; variance missed per mode; thresholds; the same answer from the sum (quiet).
Second control: the same cut by heights in other networks trained on the task (replica/, if weights are there) and in this
network with the 13 x 13 non-pulse block's columns shuffled? (not a working network: skipped).
Output: runner_control2.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, sample, w                                 # noqa: E402
from modes import LEFT, NAMES                                            # noqa: E402

o = np.array(ORD); C = [1, 6, 7, 8]
N = 100_000
X = np.maximum(sample(N, seed=1307), 0); rng = np.random.default_rng(5); R = np.arange(N)


def final(X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


od = np.argsort(-X, 1); M, S = X[R, od[:, 0]], X[R, od[:, 1]]
q = (S > 0) & (od[:, 0] < 8) & (od[:, 1] < 8)
h = final(X); ans = (h @ U.T).argmax(1)
c = M * rng.random(N); xi = rng.random(X.shape); half = rng.random(X.shape) < 0.5
splits = {"height": np.minimum(X, c[:, None]), "scale": X * xi, "inputs": X * half, "half": X / 2,
          "height, c = S": np.minimum(X, S[:, None]), "inputs: maximum | rest": np.where(np.arange(10) == od[:, [0]], 0, X)}
out = [f"{N:,} sequences (negative inputs set to 0), quiet final states {q.mean():.3f}", "",
       "split                      state error | variance missed: " + " ".join(f"{k:>7s}" for k in NAMES) + " | thresholds 1,6,7,8 rms/M | same answer (quiet)  its share naming the maximum"]
for lab, u in splits.items():
    s = final(u) + final(X - u); d = s - h
    r = []
    for k in NAMES:
        a, b = h[q][:, o] @ LEFT[k], d[q][:, o] @ LEFT[k]
        r.append(np.mean(np.abs(b) ** 2) / np.mean(np.abs(a - a.mean()) ** 2))
    th = np.sqrt(np.mean(((d[q] @ W[C].T) / -w[C] / M[q][:, None]) ** 2))
    an = (s @ U.T).argmax(1)
    out.append(f"   {lab:24s} {np.sqrt((d[q] ** 2).sum(1).mean() / (h[q] ** 2).sum(1).mean()):.3f}     |                   " + " ".join(f"{x:7.3f}" for x in r)
               + f" |       {th:.3f}            |   {np.mean((an == ans)[q]):.3f}     {np.mean((an == od[:, 0])[q]):.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_control2.txt").write_text(txt + "\n", encoding="utf-8")
