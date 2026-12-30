"""Runner, 2026-12-30 (units brainstorm, round 3). Do the units of units_joint.md account for all 16 numbers of the state?

Readings of h_t (16 rows):  neuron 2 (M);  comparators' rotating pair (2, left vectors of their own block);  the comparators' two
forgotten directions (newest input + fast number);  scores of the inputs of age 2..9 (8);  neurons 4, 5, 9.
(1) is the 16 x 16 matrix invertible, and how well conditioned after scaling every reading to sd 1 on natural states?
(2) which reading is nearly a combination of the others?
(3) 'don't care' test in the state, not only in the scores: at step 6, push the scores of all old inputs that are below the
    floor up or down at random (kept below S - 0.15 M, total unchanged) by changing the state along these coordinates only (all
    other readings fixed), clip at 0, run on: answers changed?  Control: the same size of push on inputs above the floor.
Output: runner_sixteen.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

C = [1, 6, 7, 8]; Us = U[::-1]; K = 61.8
lam, V = np.linalg.eig(W[np.ix_(C, C)]); L = np.linalg.inv(V); i = np.argsort(-abs(lam))
T = np.zeros((16, 16)); names = ["neuron 2", "lead cos", "lead sin", "forgotten 1", "forgotten 2"] + [f"score age {a}" for a in range(2, 10)] + ["neuron 4", "neuron 5", "neuron 9"]
T[0, 2] = 1; T[1, C], T[2, C] = L[i[0]].real, L[i[0]].imag; T[3, C], T[4, C] = L[i[2]].real, L[i[2]].imag
T[5:13] = Us[2:10]; T[13, 4] = T[14, 5] = T[15, 9] = 1
N = 60_000
X = sample(N, seed=1340); y = np.argsort(X, 1)[:, -2]


def run(h, t0):
    for t in range(t0, 10):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


h = np.zeros((N, 16))
for t in range(8):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
Z = h @ T.T; sd = Z.std(0); Tn = T / sd[:, None]
s = np.linalg.svd(Tn * h.std(0)[None], compute_uv=False)
out = [f"(1) readings scaled to sd 1, neurons scaled to sd 1: singular values {np.round(s, 3)}, condition number {s[0] / s[-1]:.0f}, rank {np.linalg.matrix_rank(T)}"]
R2 = []
for j in range(16):
    o = [k for k in range(16) if k != j]
    co = np.linalg.lstsq(np.c_[Z[:, o], np.ones(N)], Z[:, j], rcond=None)[0]
    R2.append(1 - np.var(Z[:, j] - np.c_[Z[:, o], np.ones(N)] @ co) / np.var(Z[:, j]))
out.append("(2) share of each reading's variance NOT predictable from the other 15: " + ", ".join(f"{n} {1 - r:.3f}" for n, r in zip(names, R2)))

t0 = 7                                                                   # state after 7 inputs
h = np.zeros((N, 16))
for t in range(t0):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
od = np.argsort(-X[:, :t0], 1); R = np.arange(N); M, S = X[R, od[:, 0]], X[R, od[:, 1]]
age = np.arange(t0)[::-1]                                                # age of input p after step t0-1: t0-1-p
z = h @ T.T                                                              # scores of ages 2..6 exist: inputs p = 0..t0-3
floor = 0.75 * S
rng = np.random.default_rng(0); keep = (S > 0.2 * M) & (od[:, 0] <= t0 - 3) & (od[:, 1] <= t0 - 3)
Ti = np.linalg.inv(T)
base = run(h.copy(), t0) @ U.T
ab = base.argmax(1)
out += ["", f"(3) state after 7 inputs, {keep.sum():,} states; push scores of some old inputs, run the last three inputs: accuracy | same answer as untouched | share of states clipped",
        f"   untouched                                         {np.mean((ab == y)[keep]):.3f} | 1.000"]
low = (X[:, :t0 - 2] < floor[:, None]); mid = (X[:, :t0 - 2] > floor[:, None]) & (X[:, :t0 - 2] < M[:, None])
r_now = (z[:, [5 + (t0 - 1 - p) - 2 for p in range(t0 - 2)]])             # scores of inputs p = 0..4
sS = r_now[R, np.minimum(od[:, 1], t0 - 3)]                               # runner-up's score
for lab, grp in (("inputs below the floor", low), ("inputs above the floor except the maximum", mid)):
    for size in (0.1, 0.2):
        d = rng.normal(size=(N, t0 - 2)) * size * K * M[:, None] * grp
        cnt = np.maximum(grp.sum(1, keepdims=True), 1); d -= (d.sum(1, keepdims=True) / cnt) * grp
        if lab.startswith("inputs below"):
            top = (sS - 0.15 * K * M)[:, None]; d = np.where(grp, np.minimum(d, np.maximum(top - r_now, 0)), 0)
        dz = np.zeros((N, 16))
        for p in range(t0 - 2):
            dz[:, 5 + (t0 - 1 - p) - 2] = d[:, p]
        h2 = h + dz @ Ti.T; cl = (h2 < -1e-9).any(1); h2 = np.maximum(h2, 0)
        a = (run(h2, t0) @ U.T).argmax(1); real = np.sqrt((d ** 2).sum(1) / cnt[:, 0])
        out.append(f"   {lab:42s} rms push {np.median(real[keep] / (K * M[keep])):.2f} M   {np.mean((a == y)[keep]):.3f} | {np.mean((a == ab)[keep]):.3f} | {np.mean(cl[keep]):.2f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_sixteen.txt").write_text(txt + "\n", encoding="utf-8")
