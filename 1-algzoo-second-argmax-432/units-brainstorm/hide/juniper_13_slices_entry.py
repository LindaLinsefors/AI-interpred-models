"""Juniper, 2026-12-30 (units brainstorm, round 3). Does the sum over height slices reproduce the entry rule?

Entry rule (measured on the real network): one step after an input x below the maximum arrives, its remembered value
is max(x, L5), L5 = neuron 5's level in the state before it arrived.

In the sum over slices the newest input is 'marked' in the slices below its own value and 'unmarked' in the slices
above it.  If an unmarked newest input is credited f per unit of height (f = neuron 5's level in that zero-one
history), the sum gives   c_sum = x + (sum of f x width over the slices above x)   instead of max(x, L5).
Guess before running: for x above L5 the sum over slices remembers the input too high, by 0.3 to 0.6 of its distance
below S; for x below L5 the two agree within 0.05 M.  The guess fails if c_sum - x stays within 0.02 M of the real
value for inputs up to 0.25 M below S.

Histories with negative inputs set to 0; nine inputs; the input looked at is the last one, x_8, when it is not one
of the top two.  L5 is taken from the real state before x_8.
Output: juniper_13_slices_entry.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, levels, sample, step

n = 40_000
X = np.maximum(sample(n, seed=1243), 0.0)
T = 9


def run_states(Xp):
    h = np.zeros((len(Xp), 16))
    for t in range(Xp.shape[1]):
        h = step(h, Xp[:, t])
    return h


pre = X[:, :T]
first8 = pre[:, :8]
srt8 = np.sort(first8, 1)[:, ::-1]
M, S = srt8[:, 0], srt8[:, 1]
x8 = pre[:, 8]
ok = (S > 0.2 * M) & ((M - S) > 0.1 * M) & (x8 < S)
pre, M, S, x8 = pre[ok], M[ok], S[ok], x8[ok]
m = len(pre)
h7 = run_states(pre[:, :8])
L5 = levels(h7, claimed=False)["L5"]
h_real = step(h7, x8)
order = np.argsort(-pre, 1)
srt = np.take_along_axis(pre, order, 1)
h_sum = np.zeros((m, 16))
for k in range(1, T + 1):
    width = srt[:, k - 1] - (srt[:, k] if k < T else 0.0)
    need = width > 0
    if need.any():
        Z = np.zeros((m, T))
        np.put_along_axis(Z, order[:, :k], 1.0, 1)
        Z = Z * (pre > 0)
        h_sum[need] += width[need, None] * run_states(Z[need])
cr = levels(h_real, n_old=1)["C"][:, 0]
cs = levels(h_sum, n_old=1)["C"][:, 0]

out = []
P = out.append


def q(v):
    v = v[np.isfinite(v)]
    if len(v) < 40:
        return "        (few)        "
    return f"{np.median(v):6.3f} [{np.quantile(v, 0.1):6.3f}, {np.quantile(v, 0.9):6.3f}]"


P(f"{m} histories (negative inputs set to 0), last input x_8 below the runner-up S of the first eight. Units of M.")
P("A. inputs above L5, by their distance below S:  remembered minus true value")
P("   (S - x)/M        n      real state                 sum over slices            sum minus real    (sum - real)/distance")
edges = [0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5]
above = x8 > L5
d = (S - x8) / M
for a, b in zip(edges[:-1], edges[1:]):
    k = above & (d >= a) & (d < b)
    if k.sum() < 40:
        continue
    P(f"   [{a:4.2f}, {b:4.2f})  {k.sum():6d}   {q(((cr - x8) / M)[k])}   {q(((cs - x8) / M)[k])}   {np.nanmedian(((cs - cr) / M)[k]):7.3f}"
      f"        {np.nanmedian(((cs - cr) / (S - x8))[k]):6.2f}")
P("B. inputs below L5, by how far below:  remembered value minus L5")
P("   (L5 - x)/M       n      real state                 sum over slices")
edges = [0, 0.05, 0.1, 0.2, 0.4, 0.8, 3]
dl = (L5 - x8) / M
for a, b in zip(edges[:-1], edges[1:]):
    k = (~above) & (dl >= a) & (dl < b)
    if k.sum() < 40:
        continue
    P(f"   [{a:4.2f}, {b:4.2f})  {k.sum():6d}   {q(((cr - L5) / M)[k])}   {q(((cs - L5) / M)[k])}")
k0 = x8 == 0
P(f"   zero inputs      {k0.sum():6d}   {q(((cr - L5) / M)[k0])}   {q(((cs - L5) / M)[k0])}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_13_slices_entry.txt").write_text(txt + "\n", encoding="utf-8")
