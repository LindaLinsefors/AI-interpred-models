"""Runner, 2026-12-30 (units brainstorm, round 3). Section 4 of units_joint.md, measured: what one input does to every
remembered value.

State after t = 4..7 inputs, then the input x.  Remembered value r(a) of an old input = the next input that would outscore it,
read linearly: r(a) - r(b) = (score(a) - score(b)) / 61.8, zero point fixed by the empty newest entry when the next input is 0
(score of the newest entry at x = 0, exact network).  Four kinds of x: below the floor F, F..S, S..M, above M (F = neuron 5's
threshold for x, found by bisection as in runner_check_juniper.py).
Table 1: median [10%, 90%] in units of M (the larger of old and new maximum) of  (a) the maximum minus the runner-up AFTER the step,
(b) the new input one step later minus its target, (c) the change of the old runner-up, (d) the change of the other old inputs
that were above / below the floor, (e) the old maximum minus its true value.
Table 2: for x between S and M and for x above M, by e = age of the old maximum when x arrives.
Guesses written before running: rows 1 and 2 leave everything within 0.05 M; in row 3 the maximum follows x (within 0.05) only for
e <= 4 and is left lower than needed for e = 5..8 (runner_hand.py: the clock's hand is not shortened there); in row 4 the others are
scrambled by about 0.2 M, worst at distance 1 from the old maximum (upwards).
Output: runner_steps.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us = U[::-1]; K = 61.8; N = 60_000


def after(h, x):
    return np.maximum(x[:, None] * w + h @ W.T, 0)


def remembered(h, t):
    """r of the inputs p = 0..t-1 (state after t inputs), as next-input values"""
    s = after(h, np.zeros(len(h))) @ Us.T
    return (s[:, [t - p for p in range(t)]] - s[:, [0]]) / K


def floor(h, M):
    lo, hi = -3 * M, -(h @ W[4]) / w[4] - 1e-9
    for _ in range(26):
        mid = (lo + hi) / 2; up = after(h, mid) @ W[5] > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


rows = []
for t in (4, 5, 6, 7):
    X = sample(N, seed=1350 + t)[:, :t + 1]; h = np.zeros((N, 16))
    for s in range(t):
        h = after(h, X[:, s])
    od = np.argsort(-X[:, :t], 1); R = np.arange(N); M, S = X[R, od[:, 0]], X[R, od[:, 1]]
    k = S > 0.2 * M
    X, h, od, M, S = X[k], h[k], od[k], M[k], S[k]; R = np.arange(len(M)); x = X[:, t]
    F = floor(h, M); r0 = remembered(h, t); h2 = after(h, x); r1 = remembered(h2, t + 1); r2 = remembered(after(h2, np.zeros(len(M))), t + 2)
    kind = np.select([x > M, x > S, x > F], [3, 2, 1], 0)
    M2 = np.maximum(M, x); iM, iS = od[:, 0], od[:, 1]
    S2 = np.select([x > M, x > S], [M, x], S)
    top = np.where(x > M, t, iM)                                          # position of the maximum after the step
    oth = np.ones((len(M), t), bool); oth[R, iM] = oth[R, iS] = False
    d = (r1[:, :t] - r0) / M2[:, None]; hi = X[:, :t] > F[:, None]
    rows.append(dict(kind=kind, e=t - iM, eS=t - iS, F=(F - S) / M2, maxgap=(r1[R, top] - S2) / M2, new1=(r1[:, t] - np.where(x > M, S2, np.maximum(x, F))) / M2,
                     new2=(r2[:, t] - np.where(x > M, S2, np.maximum(x, F))) / M2, oldS=(r1[R, iS] - S) / M2, oldM=(r1[R, iM] - M) / M2, dS=d[R, iS], dM=d[R, iM],
                     up=np.where(oth & hi, d, np.nan), lo=np.where(oth & ~hi, d, np.nan), dist=(np.arange(t)[None] - iM[:, None]), oth=np.where(oth, d, np.nan),
                     best=(np.where(np.arange(t + 1)[None] == np.where(x > M, iM, np.where(x > S, t, iS))[:, None], -9, r1).max(1) - S2) / M2))
q = lambda v: "      -             " if np.isfinite(v).sum() < 50 else f"{np.nanmedian(v):+.2f} [{np.nanquantile(v, .1):+.2f}, {np.nanquantile(v, .9):+.2f}]"
c = lambda key: np.concatenate([r[key].ravel() for r in rows])
rep = lambda key: np.concatenate([np.repeat(r[key], r["oth"].shape[1]) for r in rows])
kind, e = c("kind"), c("e")
names = ["x below the floor", "floor < x < S", "S < x < M", "x above M"]
out = [f"{len(kind):,} states, 4..7 inputs read, S > 0.2 M, N(0,1), seeds 1354..1357; medians [10%, 90%] in units of the maximum after the step", "",
       "TABLE 1   kind of input       share | maximum - runner-up   | new input after 1 step - target | after 2 steps - target | old runner-up - its value | its change            | change of others above F | change of others below F | largest wrong one - runner-up"]
for i, n in enumerate(names):
    k = kind == i; kk = rep("kind") == i
    out.append(f"   {n:20s}     {k.mean():.2f} | {q(c('maxgap')[k])} |  {q(c('new1')[k])}          |  {q(c('new2')[k])} |   {q(c('oldS')[k])}   | {q(c('dS')[k])} |   {q(c('up')[kk])}   |   {q(c('lo')[kk])}   | {q(c('best')[k])}")
out += ["   target of the new input: max(x, F); if x is above M: the new runner-up (= old maximum)", "",
        "TABLE 2a  x between S and M, by age e of the maximum when x arrives:   maximum - x   |  change of the maximum   |  new input after 1 step - x  |  change of the old runner-up"]
for a in range(1, 8):
    k = (kind == 2) & (e == a); out.append(f"      e = {a}   n = {k.sum():6,}   {q(c('maxgap')[k])} | {q(c('dM')[k])} | {q(c('new1')[k])} | {q(c('dS')[k])}")
out += ["", "TABLE 2b  x above M, by age e of the old maximum:   old maximum - its true value  | its change  |  old runner-up - its value  |  new maximum - old maximum"]
for a in range(1, 8):
    k = (kind == 3) & (e == a); out.append(f"      e = {a}   n = {k.sum():6,}   {q(c('oldM')[k])} | {q(c('dM')[k])} | {q(c('oldS')[k])} | {q(c('maxgap')[k])}")
out += ["", "TABLE 3   change of the other old inputs by distance d from the old maximum (d > 0: arrived later):     S < x < M           |     x above M"]
D = np.concatenate([r["dist"].ravel() for r in rows]); kk = rep("kind"); oc = c("oth")
for a in (-4, -3, -2, -1, 1, 2, 3, 4):
    out.append(f"      d = {a:+d}    {q(oc[(kk == 2) & (D == a)])} | {q(oc[(kk == 3) & (D == a)])}")
txt = "\n".join(out); print(txt); (HERE / "runner_steps.txt").write_text(txt + "\n", encoding="utf-8")
