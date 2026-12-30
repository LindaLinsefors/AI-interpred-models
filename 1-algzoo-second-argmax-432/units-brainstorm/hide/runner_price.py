"""Runner, 2026-12-30 (units brainstorm, round 3). 'One price': is a unit of input height worth the same number of score points in
every place where the network keeps it?  If yes, remembered values stay constant for a reason that can be read off the weights.

(1) weights only.  Points per unit of x, own score minus the score of the newest, empty place:
    age 0: the input itself, (Us[0] - Us[b]) . w over the 13 non-pulse neurons, median over b;
    age a >= 1: x above the floor makes neuron 5 fire g5 (x - F) one step later, g5 = W[5, N] . w[N] (N = 13 non-pulse neurons);
    that pulse is written into N by W[N, 5] and carried by A = W[N, N]:  g5 (Us[a] - Us[0]) . (pulse pattern a steps after arrival).
    Largest effect on any other old place in the same units ('spill').
(2) real network, N(0,1): finite differences.  x arrives as contender (F < x < S, or S < x < M); raise it by d = 0.01 M where that
    changes no on/off decision at its own step; dr/dx = change of its remembered value / d, for every later age, all later inputs
    kept, split by whether a new maximum or new runner-up arrived since.
Guess before running: (1) between 0.9 and 1.15 of 61.8 at every age; (2) 1.0 within 0.05 in quiet stretches, and still
near 1 after later events because the mark is written once and only moves.
Outcome: both guesses failed; (1) 1.11 rising to 1.65, (2) 1.14 to 1.31 for F < x < S, 1.02 to 1.08 for S < x < M, broad after later
events. But (1) predicts (2) within 0.03 for F < x < S at ages 1 to 5.
Output: runner_price.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us = U[::-1]; P = [4, 5, 9]; N13 = [n for n in range(16) if n not in P]; K = 61.8
A = W[np.ix_(N13, N13)]; g5 = W[5, N13] @ w[N13]
out = [f"(1) weights only; g5 = {g5:.2f} units of neuron 5 per unit of x above the floor", "    age   points per unit of x   / 61.8    largest spill on another old place / 61.8 (its age)"]
v = np.array([(Us[0] - Us[b])[N13] @ w[N13] for b in range(1, 10)])       # not a new maximum: the pulse neurons stay off
out.append(f"     0        {np.median(v):6.1f}            {np.median(v) / K:.2f}      (the input itself; over the nine other places {v.min():.1f} .. {v.max():.1f})")
pat = np.zeros(16); pat[5] = 1.0                                          # one step after arrival the pulse sits in neuron 5
for a in range(1, 10):
    s = g5 * (Us @ pat); own = s[a] - s[0]; oth = [(s[b] - s[0], b) for b in range(2, 10) if b != a]
    m = max(oth, key=lambda z: abs(z[0]))
    out.append(f"     {a}        {own:6.1f}            {own / K:.2f}      {m[0] / K:+.2f} ({m[1]})")
    new = np.zeros(16); new[N13] = W[N13, 5] * pat[5] + A @ pat[N13]; pat = new


def after(h, x):
    return np.maximum(x[:, None] * w + h @ W.T, 0)


n = 400_000; X = sample(n, seed=1360); res = {}
Hs = [np.zeros((n, 16))]
for t in range(10):
    Hs.append(after(Hs[-1], X[:, t]))


def r_of(h, a):
    s = after(h, np.zeros(len(h))) @ Us.T
    return (s[:, a + 1] - s[:, 0]) / K                                    # a = age now, a + 1 when the next input is read


for t in range(3, 8):
    top = np.sort(X[:, :t], 1); M, S = top[:, -1], top[:, -2]; x = X[:, t]
    n5 = Hs[t + 1] @ W[5]                                                 # neuron 5's drive one step later without the next input
    for lab, k in (("F < x < S", (n5 > 0.3 * M) & (x < 0.98 * S)), ("S < x < M", (n5 > 0.3 * M) & (x > 1.02 * S) & (x < 0.9 * M))):
        k &= S > 0.2 * M; d = 0.01 * M[k]; h, h2 = after(Hs[t][k], x[k]), after(Hs[t][k], x[k] + d)
        same = ((h > 0) == (h2 > 0)).all(1); big = np.maximum(M, x)[k]; sec = np.sort(X[k][:, :t + 1], 1)[:, -2]; quiet = np.ones(k.sum(), bool)
        for a in range(0, 9 - t):
            if a:
                xa = X[k][:, t + a]; h, h2 = after(h, xa), after(h2, xa); quiet &= xa < sec
            sl = (r_of(h2, a) - r_of(h, a)) / d
            for q in (True, False):
                res.setdefault((lab, a, q), []).append(sl[same & (quiet == q)])
out += ["", "(2) real network: change of its own remembered value per unit of x, median [10%, 90%]", "    age when read | kind of input |  nothing at or above the runner-up since       |  a new runner-up or new maximum since"]
for lab in ("F < x < S", "S < x < M"):
    for a in range(0, 6):
        c = []
        for q in (True, False):
            z = np.concatenate(res.get((lab, a, q), [np.array([])])); c.append(f"{np.median(z):+.2f} [{np.quantile(z, .1):+.2f}, {np.quantile(z, .9):+.2f}]  n = {len(z):6,}" if len(z) > 100 else "   -" + " " * 31)
        out.append(f"        {a + 1}         |  {lab}    |  {c[0]}     |  {c[1]}")
txt = "\n".join(out); print(txt); (HERE / "runner_price.txt").write_text(txt + "\n", encoding="utf-8")
