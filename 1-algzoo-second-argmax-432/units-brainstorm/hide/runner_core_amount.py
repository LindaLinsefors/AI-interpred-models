"""Runner, 2026-12-30 (units brainstorm, round 5). Amount of the core pattern c: I get 0.76 M + 0.24 S with 0.2% of the variance left, Kestrel 0.60 M + 0.33 S
with 14% (scale differs; the ratio S / M and the variance left should not). Mine: both top inputs at least 2 steps old. Theirs: all ages, steps 3 to 8.
Same amount, same seeds, four selections.  Guess: with all ages I get their numbers, because a new maximum reaches the core one step late (neuron 4's pulse).
Output: runner_core_amount.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import W, sample, w                                         # noqa: E402
from modes import LEFT, ORD, RIGHT                                      # noqa: E402

o, C, B = np.array(ORD), [1, 6, 7, 8, 2], [0, 3, 10, 11, 12, 13, 14, 15]


def slow(idx, z):
    lam, V = np.linalg.eig(W[np.ix_(idx, idx)]); v = np.real(V[:, int(np.argmin(abs(lam - z)))]); f = np.zeros(16); f[idx] = v / np.linalg.norm(v) * np.sign(v.sum()); return f


Rl, Rr = np.zeros(16), np.zeros(16); Rl[o], Rr[o] = np.real(RIGHT["level"]), np.real(RIGHT["runner"])
co = np.linalg.lstsq(np.c_[slow(C, .959), slow(B, 1.025)], np.c_[Rl, Rr], rcond=None)[0]; sc = np.array([29.67, 32.27])
rows = []
for t in range(3, 9):                                                   # state after x_t
    X = sample(60_000, seed=2100 + t)[:, :t + 1]; h = np.zeros((len(X), 16))
    for s in range(t + 1):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    q = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = S > .2 * M
    z = np.c_[np.real(h[:, o] @ LEFT["level"]), np.real(h[:, o] @ LEFT["runner"])] @ co.T / sc
    rows.append(np.c_[z, M, S, t - q[:, 0], t - q[:, 1]][k])
D = np.concatenate(rows); out = [f"{len(D):,} states, steps 3 to 8, S > 0.2 M; amounts in input units (as in runner_two_patterns.txt)"]
for nm, k in (("all ages", D[:, 4] >= 0), ("maximum at least 1 step old", D[:, 4] >= 1), ("maximum at least 1, runner-up at least 2", (D[:, 4] >= 1) & (D[:, 5] >= 2)), ("both at least 1", (D[:, 4] >= 1) & (D[:, 5] >= 1)), ("both at least 2", (D[:, 4] >= 2) & (D[:, 5] >= 2))):
    line = f"    {nm:42s} n {k.sum():7,d}"
    for j, lab in ((0, "core"), (1, "belt")):
        y, A = D[k, j], D[k][:, 2:4]; cf = np.linalg.lstsq(A, y, rcond=None)[0]; r = y - A @ cf
        line += f"   {lab}: {cf[0]:+.2f} M {cf[1]:+.2f} S, left {np.var(r) / np.var(y):.3f}, |miss| < {np.quantile(abs(r / D[k, 2]), .8):.3f} M in 80%"
    out.append(line)
txt = "\n".join(out); print(txt); (HERE / "runner_core_amount.txt").write_text(txt + "\n", encoding="utf-8")
