"""Runner, 2026-12-30 (units brainstorm, round 5). Do the two amounts (first = core pattern, second = belt pattern; runner_two_patterns.py) persist?
(1) weights: one step of the resting map inside the level-runner plane, in input units:  first' = a first + b second,  second' = c first + d second.
(2) real states (S > 0.2 M before the step, 4..7 inputs read): change over one step in units of M, by kind of the input x; F = neuron 5's level.
    The step after an event is excluded by asking that both top inputs are at least 1 step old; the change is taken from the state right after x to one
    step later for 'event' rows too (columns: at the step of x | one step later, next input = 0).
Guess (1): diagonal 0.99, off-diagonal below 0.04.  (2) low input: both within 0.02 M in 80% of cases; a new runner-up lowers second and leaves first
within 0.05; a new maximum changes first only one step later (neuron 4's pulse).
Output: runner_two_patterns_steps_settled.txt (default) and ..._all.txt (argument 'all': pulses may still be in flight)"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import W, sample, w                                         # noqa: E402
from modes import LEFT, ORD, RIGHT                                      # noqa: E402

o, C, B = np.array(ORD), [1, 6, 7, 8, 2], [0, 3, 10, 11, 12, 13, 14, 15]
step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)


def slow(idx, z):
    lam, V = np.linalg.eig(W[np.ix_(idx, idx)]); v = np.real(V[:, int(np.argmin(abs(lam - z)))]); f = np.zeros(16); f[idx] = v / np.linalg.norm(v); return f


c, b = slow(C, .959), slow(B, 1.025); c *= np.sign(c.sum()); b *= np.sign(b.sum())
Rl, Rr = np.zeros(16), np.zeros(16); Rl[o], Rr[o] = np.real(RIGHT["level"]), np.real(RIGHT["runner"])
co = np.linalg.lstsq(np.c_[c, b], np.c_[Rl, Rr], rcond=None)[0]; sc = np.array([29.67, 32.27])          # scales from runner_two_patterns.txt
MODE = sys.argv[1] if len(sys.argv) > 1 else "settled"                  # settled: no pulse of neurons 4, 5, 9 still in the state before x
T = np.diag(1 / sc) @ co @ np.diag([1.0098, .9735]) @ np.linalg.inv(co) @ np.diag(sc)
out = ["(1) resting map in the plane, input units", f"    first'  = {T[0, 0]:.3f} first {T[0, 1]:+.3f} second", f"    second' = {T[1, 0]:+.3f} first {T[1, 1]:+.3f} second"]
amt = lambda h: np.c_[np.real(h[:, o] @ LEFT["level"]), np.real(h[:, o] @ LEFT["runner"])] @ co.T / sc


def floor(h, M):
    lo, hi = -3 * M, -(h @ W[4]) / w[4] - 1e-9
    for _ in range(26):
        mid = (lo + hi) / 2; up = step(h, mid) @ W[5] > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


rows, FF = [], []
for t in (4, 5, 6, 7):
    X = sample(40_000, seed=2000 + t)[:, :t + 1]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = step(h, X[:, s])
    q = np.argsort(-X[:, :t], 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = (S > .2 * M) & (np.maximum(q[:, 0], q[:, 1]) <= t - 2) & ((h[:, [4, 5, 9]].sum(1) == 0) | (MODE == "all"))
    h, x, M, S = h[k], X[k, t], M[k], S[k]; F = floor(h, M); h1 = step(h, x); h2 = step(h1, 0 * x); n = np.maximum(M, x)[:, None]
    FF.append(np.c_[F, floor(h1, n[:, 0])] / n); rows.append(np.c_[amt(h) / n, amt(h1) / n, amt(h2) / n, np.select([x > M, x > S, x > F], [3, 2, 1], 0), S / n[:, 0], x / n[:, 0], M / n[:, 0]])
D = np.concatenate(rows); kind = D[:, 6]
q3 = lambda v: f"{np.median(v):+.3f} [{np.quantile(v, .1):+.3f}, {np.quantile(v, .9):+.3f}]"
out += ["", f"(2) n = {len(D):,}; changes in units of the maximum after the step", "    kind of x             first: at the step         one step later             second: at the step        one step later"]
for i, nm in enumerate(("below the floor", "floor to runner-up", "runner-up to maximum", "above the maximum")):
    k = kind == i; out.append(f"    {nm:20s}  {q3((D[:, 2] - D[:, 0])[k])}  {q3((D[:, 4] - D[:, 0])[k])}  {q3((D[:, 3] - D[:, 1])[k])}  {q3((D[:, 5] - D[:, 1])[k])}   n {k.sum()}")
FF = np.concatenate(FF); out += ["    the measured floor F, and first - second, change over the step:"]
for i, nm in enumerate(("below the floor", "floor to runner-up", "runner-up to maximum", "above the maximum")):
    k = kind == i; out.append(f"    {nm:20s}  F {q3((FF[:, 1] - FF[:, 0])[k])}   first - second, one step later {q3((D[:, 4] - D[:, 5] - D[:, 0] + D[:, 1])[k])}")
k = kind == 2; A = np.c_[D[k, 8] - D[k, 7]]; y = (D[:, 5] - D[:, 1])[k]
out.append(f"    new runner-up: change of second = {np.linalg.lstsq(A, y, rcond=None)[0][0]:+.2f} (x - S), variance left {np.var(y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) / np.var(y):.2f};   of first = {np.linalg.lstsq(A, (D[:, 4] - D[:, 0])[k], rcond=None)[0][0]:+.2f} (x - S)")
k = kind == 3; A = np.c_[D[k, 9], D[k, 8]]
for nm, j in (("first", 4), ("second", 5)):
    cf = np.linalg.lstsq(A, D[k, j], rcond=None)[0]; out.append(f"    new maximum, one step later: {nm} = {cf[0]:+.2f} M_old {cf[1]:+.2f} x, variance left {np.var(D[k, j] - A @ cf) / np.var(D[k, j]):.2f}")
txt = "\n".join(out); print(txt); (HERE / f"runner_two_patterns_steps_{MODE}.txt").write_text(txt + "\n", encoding="utf-8")
