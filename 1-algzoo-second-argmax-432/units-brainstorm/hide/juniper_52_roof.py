"""Juniper, 2026-12-30.  The shape of the comparators' part ('ceiling') over the places, and what the belt's part ('deficit') is.

juniper_48: remembered value = ceiling - deficit (+ pulse part, within 0.015 M from reading age 2).  The ceiling is 0.04-0.36 M
below S at the maximum's own place and 0.25-0.50 M above S at the runner-up's.  Is it a flat roof at about M with one notch,
so that the deficit is simply 'how far the input is remembered below the maximum'?  Or a wave over the places?
d = (age of the place) - (age of the maximum): 0 is the maximum's place, positive = older than the maximum.
Guesses written before running (16:27):
 1. for |d| >= 2 the mean ceiling is within 0.15 M of M; at |d| = 1 it is lower (between S and M); the notch below S is at d = 0 only.
 2. for inputs other than the maximum, deficit = c (M - remembered value) with c between 0.8 and 1.2 and under 30% of the
    variance of the deficit left, for |d| >= 2.
 3. from the single-1 thresholds (nothing fitted) the ceiling's height above S, in units of the lead, correlates above 0.9 with
    the measured one over the cells (place age, maximum's age), but is off at the maximum's own place.
States: steps 3..9, S > 0.2 M, reading ages 2 to 8.  Output: juniper_52_roof.txt
"""
import os
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

BELT = [0, 3, 10, 11, 12, 13, 14, 15, 2]
COMP = [7, 1, 6, 8]
TAG = os.environ.get("JUNIPER_DATA", "")
d_ = np.load(HERE / f"juniper_30_units_data{TAG}.npz")
X, H, V = d_["X"], d_["H"], d_["V"]
n = len(X); idx = np.arange(n)
zero = np.zeros(n)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
omega = np.array([(U[9 - a] - U[9])[COMP] * np.abs(w[COMP]) / beta[a] for a in range(10)])   # row = reading age

# thresholds after a single input of 1, by its age in the state (0..8): p[age, comparator]
p = np.zeros((9, 4))
h = np.zeros((1, 16))
for a in range(9):
    h = step(h, np.array([1.0 if a == 0 else 0.0]))
    p[a] = (h @ W[COMP].T)[0] / np.abs(w[COMP])

rows = []
for t in range(3, 10):
    h1 = step(H[:, t], zero)
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    aM = t - pM
    for a in range(2, min(t + 2, 9)):                         # reading age; the input is a - 1 steps old in the state
        pos = t - (a - 1)
        dU = (U[9 - a] - U[9]) / beta[a]
        ceil = h1[:, COMP] @ dU[COMP]
        defi = -(h1[:, BELT] @ dU[BELT])
        v = V[:, t, pos]
        kind = np.where(pos == pM, 0, np.where(pos == pS, 1, 2))
        pred = S + (M - S) * (np.maximum(p[np.minimum(aM, 8)], 0) @ omega[a])   # single-1 thresholds, nothing fitted
        ok = (S > 0.2 * M) & np.isfinite(v)
        rows.append(np.column_stack([np.full(n, a), (a - 1) - aM, kind, M, S, v, ceil, defi, pred, aM])[ok])
r = np.concatenate(rows)
a_, d, kind, M, S, v, ceil, defi, pred, aM = r.T
lead = M - S
out = [f"{len(r)} (state, old input) pairs.  d = place's age minus the maximum's age.  Units of M unless said.",
       "A. the ceiling by d:  mean and sd of (ceiling - M) | of (ceiling - S) | ceiling - S = pi (M - S) through zero: pi, variance left | the same from the single-1 thresholds: pi | pairs"]
for dd in range(-7, 8):
    g = d == dd
    if g.sum() < 500:
        continue
    y = ceil[g] - S[g]
    pi = (lead[g] @ y) / (lead[g] @ lead[g])
    pip = (lead[g] @ (pred[g] - S[g])) / (lead[g] @ lead[g])
    out.append(f"   d = {dd:+d}: {np.mean((ceil[g] - M[g]) / M[g]):+.3f} ({np.std((ceil[g] - M[g]) / M[g]):.3f}) | {np.mean(y / M[g]):+.3f} ({np.std(y / M[g]):.3f}) | {pi:+.2f}, {np.mean((y - pi * lead[g]) ** 2) / np.var(y):.2f} | {pip:+.2f} | {int(g.sum())}")
cells = []
for a in range(2, 9):
    for am in range(1, 8):
        g = (a_ == a) & (aM == am)
        if g.sum() > 300:
            cells.append(((lead[g] @ (ceil[g] - S[g])) / (lead[g] @ lead[g]), (lead[g] @ (pred[g] - S[g])) / (lead[g] @ lead[g]), (a - 1) == am))
c = np.array(cells)
out.append(f"   over the {len(c)} cells (reading age, maximum's age >= 1): correlation of measured pi with the single-1 prediction {np.corrcoef(c[:, 0], c[:, 1])[0, 1]:.3f}; rms difference {np.sqrt(np.mean((c[:, 0] - c[:, 1]) ** 2)):.2f};"
           f" at the maximum's own place measured {np.mean(c[c[:, 2] > 0, 0]):+.2f}, predicted {np.mean(c[c[:, 2] > 0, 1]):+.2f} (mean over ages)")
out.append("\nB. the deficit of inputs other than the maximum against (M - remembered value): deficit = c (M - v) through zero")
for name, g0 in (("runner-up", kind == 1), ("another input", kind == 2)):
    for lab, g1 in (("|d| = 1", np.abs(d) == 1), ("|d| >= 2", np.abs(d) >= 2), ("all", np.abs(d) >= 1)):
        g = g0 & g1
        z = M[g] - v[g]
        cc = (z @ defi[g]) / (z @ z)
        out.append(f"   {name:14s} {lab:9s}: c = {cc:.2f}, variance of the deficit left {np.mean((defi[g] - cc * z) ** 2) / np.var(defi[g]):.2f};  mean deficit {np.mean(defi[g] / M[g]):.3f}, mean (M - v) {np.mean(z / M[g]):.3f};  rms of [deficit - (M - v)] = {np.sqrt(np.mean(((defi[g] - z) / M[g]) ** 2)):.3f} M")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_52_roof{TAG}.txt").write_text(txt + "\n", encoding="utf-8")
