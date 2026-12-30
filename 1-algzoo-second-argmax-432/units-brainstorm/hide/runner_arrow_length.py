"""Runner, 2026-12-30 (units brainstorm, round 5). How long is the arrow? Kestrel: the clock's length follows M - 0.75 S better than M - S.
Length of the clock coordinate, and of the comparators' + neuron 2's own rotation (block {1, 6, 7, 8, 2}, 0.933 @ 42 deg), against k (M - c S):
best c and share of variance left, pooled over states with the maximum at least 2 steps old, S > 0.2 M; per age of the maximum below.
Guess: the comparators' own rotation has c closer to 1 than the clock mode.
Output: runner_arrow_length.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import W, sample, w                                         # noqa: E402
from modes import LEFT, ORD                                             # noqa: E402

o, C = np.array(ORD), [1, 6, 7, 8, 2]
lam, V = np.linalg.eig(W[np.ix_(C, C)]); L = np.linalg.inv(V); i = int(np.argmin(abs(lam - .933 * np.exp(1j * np.radians(42)))))
rows = []
for t in (4, 5, 6, 7, 8, 9):
    X = sample(40_000, seed=1800 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    q = np.sort(X, 1); M, S = q[:, -1], q[:, -2]; a = t - 1 - X.argmax(1); k = (S > .2 * M) & (a >= 2)
    rows.append(np.c_[abs(h[:, o] @ LEFT["clock"]), abs(h[:, C] @ L[i]), M, S, a][k])
D = np.concatenate(rows); M, S, a = D[:, 2:].T


def best(y, m, s):
    left = lambda c: (lambda v: np.mean((y - v * (y @ v) / (v @ v)) ** 2) / np.var(y))(m - c * s)
    cs = np.arange(0, 1.21, .01); v = [left(c) for c in cs]; j = int(np.argmin(v)); return cs[j], v[j], left(1.0), left(.75)


out = [f"n = {len(D):,}; best c in k (M - c S), share of variance left at best c | at c = 1 | at c = 0.75"]
for j, nm in enumerate(("clock mode", "comparators' + neuron 2's own rotation")):
    out.append(f"{nm:42s} pooled: c = {best(D[:, j], M, S)[0]:.2f}, " + " | ".join(f"{x:.3f}" for x in best(D[:, j], M, S)[1:]))
    out.append("    by age of the maximum 2..8: " + "  ".join(f"{int(b)}: c {best(D[a == b, j], M[a == b], S[a == b])[0]:.2f} ({best(D[a == b, j], M[a == b], S[a == b])[1]:.3f})" for b in range(2, 9)))
txt = "\n".join(out); print(txt); (HERE / "runner_arrow_length.txt").write_text(txt + "\n", encoding="utf-8")
