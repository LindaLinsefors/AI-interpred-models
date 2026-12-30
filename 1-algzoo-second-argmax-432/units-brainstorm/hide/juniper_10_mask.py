"""Juniper, 2026-12-30 (units brainstorm). What a new maximum does to the claimed values of the other old inputs.

Before a new maximum the old maximum's claimed value is held below the runner-up's ('masked').
depth := (true value of the old maximum) - (its claimed value before the step).
At the step of a new maximum the old maximum's claimed value becomes its true value, so it rises by depth.
Question: by how much do the claimed values of the OTHER old inputs change, as a share of depth, and does that share
depend only on how many steps apart from the old maximum they arrived (d = their age - the old maximum's age)?
Guess before running: yes, roughly cos(42.75 deg x d): about 0.7 at one step apart, 0.1 at two, -0.6 at three,
-1 at four; the spread of the share around its mean is below 0.2 for |d| <= 3.
Output: juniper_10_mask.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, levels, sample, step

n = 40_000
X = sample(n, seed=1239)
out = []
P = out.append
h = np.zeros((n, 16))
D, SH, AGE1, GAPR, EOLD = [], [], [], [], []
for t in range(9):
    if 3 <= t <= 8:
        hist = X[:, :t]
        order = np.argsort(-hist, 1)
        M = np.take_along_axis(hist, order[:, :1], 1)[:, 0]
        S = np.take_along_axis(hist, order[:, 1:2], 1)[:, 0]
        pM = order[:, 0]
        newmax = (X[:, t] > M) & (S > 0.2 * M)
        if newmax.sum() > 0:
            a = levels(h[newmax], n_old=t)["C"][:, ::-1]             # column s = input s
            b = levels(step(h[newmax], X[newmax, t]), n_old=t + 1)["C"][:, ::-1][:, :t]
            pm = pM[newmax]
            depth = M[newmax] - a[np.arange(len(pm)), pm]
            dc = b - a
            for s_ in range(t):
                d = (t - s_) - (t - pm)                               # age of slot - age of old maximum
                keep = (pm != s_) & np.isfinite(dc[:, s_]) & (depth > 0.05 * M[newmax])
                D.append(d[keep]); SH.append((dc[:, s_] / depth)[keep]); AGE1.append(np.full(keep.sum(), t - s_))
                GAPR.append(((M - S)[newmax] / M[newmax])[keep]); EOLD.append((t - pm)[keep])
    h = step(h, X[:, t])
D, SH, AGE1, GAPR, EOLD = map(np.concatenate, (D, SH, AGE1, GAPR, EOLD))
P(f"new maxima at steps 3..8 with S > 0.2 M; {len(D)} (event, other old input) pairs. share = change of claimed value / depth")
P("   d = age of the input - age of the old maximum (negative: arrived after the old maximum)")
P("    d      n    mean share   sd    cos(42.75 d)   | inputs at least 2 steps old only: mean  sd")
for d in range(-7, 8):
    m = D == d
    if m.sum() < 200:
        continue
    m2 = m & (AGE1 >= 2)
    P(f"   {d:3d} {m.sum():6d}   {SH[m].mean():7.2f}  {SH[m].std():6.2f}   {np.cos(np.radians(42.75 * d)):7.2f}      |"
      f"   {SH[m2].mean():7.2f} {SH[m2].std():6.2f}")
P("")
m = AGE1 >= 2
A = np.c_[np.cos(np.radians(42.75 * D[m])), np.sin(np.radians(42.75 * D[m])), np.ones(m.sum())]
coef, res, *_ = np.linalg.lstsq(A, SH[m], rcond=None)
r2 = 1 - ((SH[m] - A @ coef) ** 2).mean() / SH[m].var()
P(f"fit share = a cos(42.75 d) + b sin(42.75 d) + c over inputs at least 2 steps old: a {coef[0]:.2f}, b {coef[1]:.2f}, "
  f"c {coef[2]:.2f}; share of the variance of the share explained: {r2:.2f}")
tab = np.array([SH[m & (D == d)].mean() for d in np.unique(D[m])])
r2t = 1 - sum(((SH[m & (D == d)] - SH[m & (D == d)].mean()) ** 2).sum() for d in np.unique(D[m])) / (SH[m].var() * m.sum())
P(f"a free value for every d explains {r2t:.2f}")
P("does the share also depend on the age of the old maximum? mean share at d = +1 and d = -1 by that age:")
for e in range(1, 8):
    P(f"   old maximum {e} steps old:  d = +1: {SH[m & (D == 1) & (EOLD == e)].mean() if (m & (D == 1) & (EOLD == e)).sum() > 100 else np.nan:6.2f}"
      f"   d = -1: {SH[m & (D == -1) & (EOLD == e)].mean() if (m & (D == -1) & (EOLD == e)).sum() > 100 else np.nan:6.2f}"
      f"   d = +2: {SH[m & (D == 2) & (EOLD == e)].mean() if (m & (D == 2) & (EOLD == e)).sum() > 100 else np.nan:6.2f}"
      f"   d = -2: {SH[m & (D == -2) & (EOLD == e)].mean() if (m & (D == -2) & (EOLD == e)).sum() > 100 else np.nan:6.2f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_10_mask.txt").write_text(txt + "\n", encoding="utf-8")
