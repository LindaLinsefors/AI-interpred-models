"""Juniper, 2026-12-30.  Every remembered value split into the comparators' part and the belt's part, at every age.

juniper_47: at the readings of age 2, 5, 6 the belt gives a place one neuron only, with a negative weight, and the maximum
drives that neuron to zero.  So there the maximum's remembered value is the comparators' part alone.  Here the same split at
every age:   remembered value = [mix of the four thresholds] + [belt: neurons 0, 3, 10-15, 2] + [pulse neurons 4, 5, 9],
exact (the linear reading is linear in the state after one more input of 0).  The mix has weights adding up to 1, so it is a
level on the input axis; the belt's part is how far the input is remembered below (or above) that level.
Guesses written before running (16:10):
 1. for the maximum the belt's part is within 0.02 M of zero at the readings of age 2, 5, 6 (seen), and NOT at 3, 4, 7, 8
    (there I expect +0.05 to +0.3 M: the maximum's own mark carried on several neurons).
 2. for the runner-up the belt's part is negative at every age, -0.2 to -0.5 M: it is remembered well below its place's mix.
 3. how far the maximum is remembered below the runner-up is a S + b (M - S) with a between 0.1 and 0.2 and b below 0.1 at the
    readings of age 2 to 4 (so it does not vanish at a tie), variance left under 40%.
Output: juniper_48_two_parts.txt
"""
import os
import sys

import numpy as np

from juniper_levels import HERE, U, step, w

BELT = [0, 3, 10, 11, 12, 13, 14, 15, 2]
COMP = [7, 1, 6, 8]
PULSE = [4, 5, 9]
TAG = os.environ.get("JUNIPER_DATA", "")                     # "_seed1301" for the second sample
d = np.load(HERE / f"juniper_30_units_data{TAG}.npz")
X, H, V = d["X"], d["H"], d["V"]
n = len(X)
zero = np.zeros(n)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
rows = []
for t in range(3, 10):
    h1 = step(H[:, t], zero)
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[np.arange(n), pM], X[np.arange(n), pS]
    for a in range(1, min(t + 2, 10)):                       # a = age at the reading; the input is a - 1 steps old now
        pos = t - (a - 1)
        dU = (U[9 - a] - U[9]) / beta[a]
        parts = [h1[:, g] @ dU[g] for g in (COMP, BELT, PULSE)]
        v = V[:, t, pos]
        kind = np.where(pos == pM, 0, np.where(pos == pS, 1, 2))
        ok = (S > 0.2 * M) & np.isfinite(v)
        assert np.allclose((parts[0] + parts[1] + parts[2])[ok], v[ok], atol=1e-8)
        rows.append(np.column_stack([np.full(n, a), kind, M, S, v, *parts])[ok])
r = np.concatenate(rows)
a_, kind, M, S, v, pc, pb, pp = r.T
lead = M - S
out = [f"{len(r)} (state, old input) pairs; steps 3..9; runner-up above 0.2 of the maximum.  Units of M.  'age' = age at the reading (the input is one step younger in the state).",
       "mean over states of:  comparators' mix - S  |  belt's part  |  pulse neurons' part  |  remembered value - S   (sd of the belt's part in brackets)"]
for k, name in enumerate(("the maximum", "the runner-up", "another input")):
    out.append(f"   {name}")
    for a in range(1, 10):
        g = (kind == k) & (a_ == a)
        if g.sum() < 200:
            continue
        out.append(f"      age {a}: {np.mean((pc[g] - S[g]) / M[g]):7.3f} | {np.mean(pb[g] / M[g]):7.3f} ({np.std(pb[g] / M[g]):.3f}) | {np.mean(pp[g] / M[g]):7.3f} | {np.mean((v[g] - S[g]) / M[g]):7.3f}     ({int(g.sum())} states)")
out.append("\nhow far the maximum is remembered below the runner-up's value S:  S - remembered value = a S + b (M - S), least squares, no constant")
for a in range(1, 10):
    g = (kind == 0) & (a_ == a)
    if g.sum() < 200:
        continue
    y = S[g] - v[g]
    A = np.column_stack([S[g], lead[g]])
    co = np.linalg.lstsq(A, y, rcond=None)[0]
    one = (M[g] @ y) / (M[g] @ M[g])
    out.append(f"   age {a}: a = {co[0]:6.3f}, b = {co[1]:6.3f}; variance left {np.mean((y - A @ co) ** 2) / np.var(y):.2f};   one number c M: c = {one:.3f}, variance left {np.mean((y - one * M[g]) ** 2) / np.var(y):.2f};"
               f"   the same for the comparators' mix alone (S - mix): a = {np.linalg.lstsq(A, S[g] - pc[g], rcond=None)[0][0]:6.3f}, b = {np.linalg.lstsq(A, S[g] - pc[g], rcond=None)[0][1]:6.3f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_48_two_parts{TAG}.txt").write_text(txt + "\n", encoding="utf-8")
