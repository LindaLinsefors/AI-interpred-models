"""Runner, 2026-12-30 (units brainstorm, round 5). The floor column of the table in section 4 of units.md: neuron 5's level F before x and after x, by kind of
input; new maximum: F' / old maximum.  States with 4..7 inputs read, S > 0.2 M (same as runner_steps.py).  Output: runner_floor_step.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import W, sample, w                                         # noqa: E402

step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)


def floor(h, M):
    lo, hi = -3 * M, -(h @ W[4]) / w[4] - 1e-9
    for _ in range(28):
        mid = (lo + hi) / 2; up = step(h, mid) @ W[5] > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


rows = []
for t in (4, 5, 6, 7):
    X = sample(50_000, seed=2200 + t)[:, :t + 1]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = step(h, X[:, s])
    q = np.sort(X[:, :t], 1); M, S = q[:, -1], q[:, -2]; k = S > .2 * M; h, x, M, S = h[k], X[k, t], M[k], S[k]
    F = floor(h, M); F1 = floor(step(h, x), np.maximum(M, x)); rows.append(np.c_[x, M, S, F, F1])
x, M, S, F, F1 = np.concatenate(rows).T
q3 = lambda v: f"{np.median(v):+.2f} [{np.quantile(v, .1):+.2f}, {np.quantile(v, .9):+.2f}]"
lo, a, b, c = x < F, (x > F) & (x < S), (x > S) & (x < M), x > M; far = x - F > .05 * M
out = [f"{len(x):,} states; median [10%, 90%]", f"below the floor ({lo.mean():.3f}):      (F' - F) / M     {q3(((F1 - F) / M)[lo])}",
       f"floor to runner-up ({a.mean():.3f}):   (F' - F)/(x - F) {q3(((F1 - F) / (x - F))[a & far])}   least squares {((F1 - F) * (x - F))[a].sum() / ((x - F) ** 2)[a].sum():.2f}",
       f"runner-up to maximum ({b.mean():.3f}): (F' - F)/(x - F) {q3(((F1 - F) / (x - F))[b & far])}   least squares {((F1 - F) * (x - F))[b].sum() / ((x - F) ** 2)[b].sum():.2f}",
       f"above the maximum ({c.mean():.3f}):    F' / old maximum {q3((F1 / M)[c])};   (F' - old M + 0.16 x) / x {q3(((F1 - M + .16 * x) / x)[c])};   x / old M {q3((x / M)[c])}"]
txt = "\n".join(out); print(txt); (HERE / "runner_floor_step.txt").write_text(txt + "\n", encoding="utf-8")
