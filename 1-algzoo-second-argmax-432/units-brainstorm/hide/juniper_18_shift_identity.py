"""Juniper, 2026-12-30 (units brainstorm, round 3). The carry rule as one identity between U and W.

Scores U h, row 9 - a for the place that is a steps old.  Write d_a(h) = (U[9 - a] - U[9]) . h for the score of place a
against the newest place.  The remembered value stays put over a step with a low input exactly when
        d_(a+1)( ReLU(W h) ) = d_a(h)      for a = 1 .. 8                      (*)
(the place is one step older and its score against the newest place is unchanged).  For a = 0 the left side, without
neuron 5, is the score an empty place inherits (E of juniper_17), and neuron 5 makes up the difference.
Test: real states (at least three inputs read), then two zero inputs; compare the two sides of (*) after the first and
after the second zero.  In input units (divided by 61.8) and in units of M.
Guess before running: for a = 1..7 the two sides differ by less than 0.03 M (sd), slope of one on the other 0.95-1.05;
worse for the maximum's place and for a = 8 (the last place).
Output: juniper_18_shift_identity.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, sample, step

g = 61.8
n = 80_000
X = sample(n, seed=1247)
out = []
P = out.append
rec = {a: [] for a in range(1, 9)}
h = np.zeros((n, 16))
zero = np.zeros(n)
for t in range(8):
    h = step(h, X[:, t])
    if t >= 2:
        hist = X[:, :t + 1]
        order = np.argsort(-hist, 1)
        M = np.take_along_axis(hist, order[:, :1], 1)[:, 0]
        S = np.take_along_axis(hist, order[:, 1:2], 1)[:, 0]
        ok = S > 0.2 * M
        h1 = step(h, zero)                                 # first zero input: places of the old inputs have ages 1..t+1
        h2 = step(h1, zero)                                # second zero
        for a in range(1, min(t + 1, 8) + 1):
            s_ = t + 1 - a                                 # the input whose place has age a after the first zero
            if s_ < 0:
                continue
            rhs = (h1 @ (U[9 - a] - U[9]))[ok] / g
            lhs = (h2 @ (U[8 - a] - U[9]))[ok] / g if a <= 8 else None
            cat = np.where(order[ok, 0] == s_, 0, np.where(order[ok, 1] == s_, 1, 2))
            rec[a].append(np.c_[lhs, rhs, M[ok], cat])

P("states after 3..8 inputs with S > 0.2 M, then two zero inputs.  d = score against the newest place / 61.8.")
P("(d_(a+1) after the second zero) minus (d_a after the first zero), in units of M: median [10%, 90%], sd; slope and R2 of one on the other")
P("   a ->a+1 |      all places                      slope   R2   |  runner-up's place          |  maximum's place            |  other places")
for a in range(1, 9):
    if not rec[a]:
        continue
    R = np.concatenate(rec[a])
    lhs, rhs, M, cat = R.T
    d = (lhs - rhs) / M
    sl = np.polyfit(rhs / M, lhs / M, 1)
    r2 = np.corrcoef(rhs / M, lhs / M)[0, 1] ** 2
    parts = []
    for c in (1, 0, 2):
        k = cat == c
        parts.append(f"{np.median(d[k]):6.3f} [{np.quantile(d[k], 0.1):6.3f}, {np.quantile(d[k], 0.9):6.3f}]" if k.sum() > 100 else "            (few)        ")
    P(f"   {a} -> {a + 1}   | {np.median(d):6.3f} [{np.quantile(d, 0.1):6.3f}, {np.quantile(d, 0.9):6.3f}] sd {d.std():.3f}   {sl[0]:5.2f}  {r2:.3f} | "
      + " | ".join(parts))

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_18_shift_identity.txt").write_text(txt + "\n", encoding="utf-8")
