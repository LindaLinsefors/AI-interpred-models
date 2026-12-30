"""Runner, 2026-12-30 (units brainstorm, round 2). Lyra's cut by heights: is the state a sum over heights?

For a height y > 0 mark every input above y.  An ideal 'largest of the others' algorithm is exactly additive over heights:
    state(x) = integral dy H(set of inputs above y) = sum_m (v_m - v_(m+1)) H(top-m positions),   v_1 > v_2 > ... > 0,
with H(set) = state after the zero-one history that is 1 on the set.  (max, leave-one-out max and x^+ are all additive so.)
Here H is measured on the network itself: 1024 zero-one histories.  How good is the sum, for the network, at step 9?
Prints: share of each mode's variance missed; accuracy of the answers read from the sum; the same with only the top 1, 2, 3
heights kept (the rest of the history lumped into the last set kept); thresholds; and where the sum fails.
Output: runner_heights1.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, sample, w                                 # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT                         # noqa: E402

o = np.array(ORD); C = [1, 6, 7, 8]


def final(X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


bits = (np.arange(1024)[:, None] >> np.arange(10)) & 1                    # bit p = input p is marked
H = final(bits.astype(float))
N = 300_000
X = sample(N, seed=1301); R = np.arange(N)
h = final(X); hpos = final(np.maximum(X, 0))
od = np.argsort(-X, 1); V = np.maximum(np.take_along_axis(X, od, 1), 0)   # v_1 >= v_2 >= ... >= 0
gaps = V - np.concatenate([V[:, 1:], np.zeros((N, 1))], 1)
masks = np.cumsum(1 << od, 1)                                            # top-m sets as integers


def heights(keep=10):
    """Sum over heights; heights below v_keep use the set of the top `keep` inputs."""
    s = np.zeros((N, 16))
    for m in range(10):
        s += gaps[:, [m]] * H[masks[:, min(m, keep - 1)]]
    return s


pM, pS = od[:, 0], od[:, 1]; M, S = X[R, pM], X[R, pS]
quiet = (S > 0) & (pM < 8) & (pS < 8)
out = [f"{N:,} sequences, seed 1301; quiet final states {quiet.mean():.3f}", ""]
sums = {"all heights": heights(), "top 4 sets": heights(4), "top 3 sets": heights(3), "top 2 sets": heights(2), "top 1 set": heights(1)}
out.append("accuracy (right answer) and agreement with the network's answer, quiet final states | all states with S > 0")
ans = (h @ U.T).argmax(1); pos = S > 0
row = lambda lab, g: out.append(f"   {lab:34s} {np.mean(((g @ U.T).argmax(1) == pS)[quiet]):.3f}  {np.mean(((g @ U.T).argmax(1) == ans)[quiet]):.3f}"
                                f"   |  {np.mean(((g @ U.T).argmax(1) == pS)[pos]):.3f}  {np.mean(((g @ U.T).argmax(1) == ans)[pos]):.3f}")
row("network", h); row("network, negative inputs set to 0", hpos)
for k, g in sums.items():
    row("sum over heights: " + k, g)
out += ["", "variance of each part missed by the sum, as a share of its variance (quiet states); second column: against the network with negatives set to 0"]
for k in NAMES:
    L = LEFT[k]
    f = lambda A: A[quiet][:, o] @ L
    a, b, c = f(h), f(hpos), f(sums["all heights"])
    v = np.mean(np.abs(a - a.mean()) ** 2)
    out.append(f"   {k:8s} {np.mean(np.abs(a - c - (a - c).mean()) ** 2) / v:.3f}   {np.mean(np.abs(b - c - (b - c).mean()) ** 2) / v:.3f}")
out += ["", "thresholds met by the next input (units of M): rms difference sum - network | sd of the network's"]
for n in C + [4]:
    th = lambda A: (A[quiet] @ W[n]) / (-w[n]) / M[quiet]
    d = th(sums["all heights"]) - th(h)
    out.append(f"   theta_{n}: {np.sqrt(np.mean(d ** 2)):.3f} (mean {d.mean():+.3f}) | {th(h).std():.3f}")
sc, ss = h @ U.T, sums["all heights"] @ U.T
out += ["", "score differences to the runner-up's entry, units of M: rms error of the sum | sd"]
T = X[R, od[:, 2]]
for lab, p in (("maximum", pM), ("third", od[:, 2]), ("newest", np.full(N, 9))):
    a = (sc[R, p] - sc[R, pS])[quiet] / M[quiet]; b = (ss[R, p] - ss[R, pS])[quiet] / M[quiet]
    out.append(f"   {lab:8s} {np.sqrt(np.mean((a - b) ** 2)):5.1f} | {a.std():5.1f}   (mean {a.mean():+.1f}, of the sum {b.mean():+.1f})")
bad = quiet & (ss.argmax(1) != ans)
out += ["", f"where the sum's answer differs from the network's (quiet, {bad.sum():,}): sum names the maximum {np.mean((ss.argmax(1) == pM)[bad]):.2f}, "
        f"third {np.mean((ss.argmax(1) == od[:, 2])[bad]):.2f}, newest {np.mean((ss.argmax(1) == 9)[bad]):.2f}"]
came = quiet & (pS > pM)
out.append(f"   agreement, runner-up came second {np.mean((ss.argmax(1) == ans)[came]):.3f}, was overtaken {np.mean((ss.argmax(1) == ans)[quiet & (pS < pM)]):.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_heights1.txt").write_text(txt + "\n", encoding="utf-8")
