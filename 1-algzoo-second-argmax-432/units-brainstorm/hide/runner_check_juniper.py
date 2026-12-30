"""Runner, 2026-12-30 (units brainstorm, round 3). Juniper's remembered values, recomputed without Juniper's code.

State after t inputs.  Remembered value c(a) of the input of age a (age counted at the next step, a >= 1): the smallest next
input x, below neuron 4's level L4, whose score is at least the score of that old input (bisection on the real network).
L4 = smallest x that fires neuron 4;  L5 = smallest LAST input that would have fired neuron 5 one step later (state before it).
 (1) x* = max_a c(a) against the runner-up S
 (2) rule 1: c(1) against max(x_last, L5), for x_last < L4 of its step; also binned by L5 / S
 (3) rule 2: change of c over a step whose input is below S
 (4) rule 3: the maximum: c against S; the old maximum's c one step after a new maximum
 (5) from the slices: c(a) = sum over slices of the zero-one network's own score differences / slope, without the conflicts
Output: runner_check_juniper.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N = 12_000
rng = np.random.default_rng(0)
Us = U[::-1]


def after(h, x):
    return np.maximum(x[:, None] * w + h @ W.T, 0)


def L4(h):
    return -(h @ W[4]) / w[4]


def remembered(h, a, M):
    """smallest x < L4 with score of the newest >= score of the old input that will be a steps old; nan if none."""
    lo, hi = -3 * M, L4(h) - 1e-9
    f = lambda x: (after(h, x) * (Us[0] - Us[a])).sum(1)
    ok = f(hi) >= 0
    for _ in range(26):
        mid = (lo + hi) / 2; up = f(mid) >= 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return np.where(ok, hi, np.nan)


def L5(h, M):
    """smallest input x at this step for which neuron 5 is on one step later (next input 0)"""
    lo, hi = -3 * M, L4(h) - 1e-9
    f = lambda x: (after(h, x) @ W[5])
    for _ in range(26):
        mid = (lo + hi) / 2; up = f(mid) > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)
Hz = [np.zeros((1024, 16))]
for t in range(10):
    Hz.append(after(Hz[-1], bits[:, t]))
q3 = lambda v: f"{np.nanmedian(v):+.3f} [{np.nanquantile(v, .1):+.3f}, {np.nanquantile(v, .9):+.3f}]"
r1, r2, r3, xs, sl = [], [], [], [], []
for t in (4, 5, 6, 7, 8):                                                # t inputs read, x_t next
    X = sample(N, seed=1320 + t)[:, :t + 1]
    h = np.zeros((N, 16))
    for s in range(t):
        h = after(h, X[:, s])
    od = np.argsort(-X[:, :t], 1); R = np.arange(N); M, S = X[R, od[:, 0]], X[R, od[:, 1]]
    k = S > 0.2 * M
    X, h, od, M, S = X[k], h[k], od[k], M[k], S[k]; R = np.arange(len(M))
    c = np.stack([remembered(h, a, M) for a in range(1, t + 1)], 1)        # c[:, a-1]
    ageM, ageS = t - od[:, 0], t - od[:, 1]
    xs.append(np.stack([(np.nanmax(np.where(np.isnan(c), -np.inf, c), 1) - S) / M, ageM, ageS], 1))
    r3.append(np.stack([(c[R, ageM - 1] - S) / M, ageM], 1))
    x = X[:, t]; h2 = after(h, x); M2 = np.maximum(M, x); l5, l4 = L5(h, M), L4(h)
    c1 = remembered(h2, 1, M2)
    below4 = x < l4
    r1.append(np.stack([c1, x, l5, S, M, below4], 1))
    S2 = np.where(x > M, M, np.maximum(S, x))
    c2 = np.stack([remembered(h2, a + 1, M2) for a in range(1, t + 1)], 1)
    low = x < np.minimum(S, l5)
    r2.append(np.stack([(c2 - c)[R, ageS - 1] / M, low, x > M, (c2[R, ageM - 1] - M) / M2, (M - S) / M], 1))
    # (5) slices: zero prefix does nothing, so the same histories sit at the end of the ten steps
    V = np.maximum(np.take_along_axis(X[:, :t], od, 1), 0); g = V - np.concatenate([V[:, 1:], np.zeros((len(M), 1))], 1)
    m = np.cumsum(1 << od, 1); Z0 = np.maximum(Hz[t] @ W.T, 0) @ Us.T       # scores after one more 0
    p = sum(g[:, [j]] * Z0[m[:, j]] for j in range(t)); p = (p[:, 1:t + 1] - p[:, [0]]) / 61.8
    sl.append(np.stack([p[R, ageS - 1] - c[R, ageS - 1], p[R, ageM - 1] - c[R, ageM - 1], M, S, p[R, ageM - 1]], 1))
xs, r1, r2, r3, sl = map(np.concatenate, (xs, r1, r2, r3, sl))
out = [f"{len(xs):,} states with 4..8 inputs read, S > 0.2 M, N(0,1), seeds 1324..1328; median [10%, 90%], units of M", "",
       f"(1) x* - S: {q3(xs[:, 0])}, sd {np.std(xs[np.isfinite(xs[:, 0]), 0]):.3f};  both top inputs 2+ old: sd {np.std(xs[np.isfinite(xs[:, 0]) & (xs[:, 1] > 1) & (xs[:, 2] > 1), 0]):.3f}"]
c1, x, l5, S, M, b4 = r1.T; b4 = b4 > 0
mx = np.maximum(x, l5)
out += ["", f"(2) rule 1, remembered value one step after arrival minus max(x, L5): all below L4 {q3(((c1 - mx) / M)[b4])}"]
for lab, k in (("x < L5", x < l5), ("L5 < x < S", (x > l5) & (x < S)), ("S < x < L4", (x > S) & (x > l5) & b4)):
    out.append(f"      {lab:12s} {np.mean(k & b4):.2f} of steps   {q3(((c1 - mx) / M)[k & b4])}")
out.append(f"      L5 / S: {q3(l5 / S)};  for x < L5 in five equal groups of L5 / S:")
z = (l5 / S)[b4 & (x < l5)]; d = ((c1 - l5) / M)[b4 & (x < l5)]; qs = np.quantile(z, np.linspace(0, 1, 6))
for a, b in zip(qs[:-1], qs[1:]):
    k = (z >= a) & (z <= b); out.append(f"         L5/S {a:.2f}..{b:.2f}: remembered - L5 {q3(d[k])}")
lowx = b4 & (x < l5); sl1 = np.polyfit(((x - l5) / M)[lowx], ((c1 - l5) / M)[lowx], 1)[0]; hi = b4 & (x > l5); sl2 = np.polyfit(((x - l5) / M)[hi], ((c1 - l5) / M)[hi], 1)[0]
out.append(f"      slope of the remembered value on x: below L5 {sl1:+.3f}, above L5 {sl2:+.3f}")
out += ["", f"(3) rule 2, change of the runner-up's remembered value over a step with a low input: {q3(r2[r2[:, 1] > 0, 0])}", "",
        f"(4) rule 3, the maximum's remembered value minus S: {q3(r3[:, 0])};  after a new maximum, minus its true value: {q3(r2[r2[:, 2] > 0, 3])}",
        "", "(5) remembered values from the slices alone (score differences of the zero-one runs / 61.8), minus the measured one:",
        f"      runner-up {q3(sl[:, 0] / sl[:, 2])};  maximum {q3(sl[:, 1] / sl[:, 2])}   (slices put the maximum at S {q3((sl[:, 4] - sl[:, 3]) / sl[:, 2])})"]
txt = "\n".join(out)
print(txt)
(HERE / "runner_check_juniper.txt").write_text(txt + "\n", encoding="utf-8")
