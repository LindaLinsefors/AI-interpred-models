"""Juniper, 2026-12-30 (units brainstorm, round 3). Attack on the sum over height slices, measured in input units.

Claim under test (round2_runner.md section 1, Lyra's cut by heights): the state after a nonnegative history x is
close to   h_sum = sum_k (v_k - v_(k+1)) H(top-k set),   v_1 > v_2 > ... the sorted positive values, H(set) = the
network's own state after the zero-one history that is 1 on the set.

I compare h_sum with the real state on the SAME history (negative inputs set to 0, so only additivity is tested),
for 9-step prefixes, by the levels both states give for the next input (juniper_levels.py):
L4, L5, xstar, and the remembered value c of every old input.

Guesses written before running:
 (a) runner-up: c from h_sum is S within 0.03 M, like the real one;
 (b) maximum: h_sum puts it level with the runner-up (c - S within 0.03 M); the real state holds it 0.12 M lower;
 (c) inputs between L5 and S that are not in the top two ('contenders'): h_sum remembers them HIGHER than the real
     state does, by a sizeable share (my guess 0.3 to 0.5) of their distance below S, because in the slices above their
     own value they are unmarked inputs and those get credit; the real state remembers them at their own value
     (my rule 1), which in slice language is a conflict at neuron 5;
 (d) so the sum over slices names a wrong old input more often than the real state when a third is close.
Output: juniper_12_slices.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, levels, sample, step

n = 20_000
X = np.maximum(sample(n, seed=1242), 0.0)          # negative inputs set to 0
T = 9                                               # prefix length
out = []
P = out.append


def run_states(Xp):
    h = np.zeros((len(Xp), 16))
    for t in range(Xp.shape[1]):
        h = step(h, Xp[:, t])
    return h


h_real = run_states(X[:, :T])
pre = X[:, :T]
order = np.argsort(-pre, 1)
srt = np.take_along_axis(pre, order, 1)
h_sum = np.zeros((n, 16))
for k in range(1, T + 1):
    width = srt[:, k - 1] - (srt[:, k] if k < T else 0.0)
    need = width > 0
    if not need.any():
        continue
    Z = np.zeros((n, T))
    np.put_along_axis(Z, order[:, :k], 1.0, 1)
    Z = Z * (pre > 0)                                # never mark a zero input
    h_sum[need] += width[need, None] * run_states(Z[need])

M, S, T3 = srt[:, 0], srt[:, 1], srt[:, 2]
ok = (S > 0.2 * M) & ((M - S) > 0.1 * M)
lr = levels(h_real[ok], n_old=T)
ls = levels(h_sum[ok], n_old=T)
Mo, So = M[ok], S[ok]
preo = pre[ok]
rank = np.argsort(np.argsort(-preo, 1), 1) + 1
Cr = lr["C"][:, ::-1]                               # column s = input s
Cs = ls["C"][:, ::-1]
age = T - np.arange(T)[None, :] + 0 * rank          # age of input s for the next input


def q(v):
    v = v[np.isfinite(v)]
    if len(v) < 30:
        return "(few)"
    return f"{np.median(v):6.3f} [{np.quantile(v, 0.1):6.3f}, {np.quantile(v, 0.9):6.3f}]"


P(f"{ok.sum()} nine-step prefixes with negative inputs set to 0, S > 0.2 M, M - S > 0.1 M.  Units of M.")
err = np.linalg.norm(h_sum[ok] - h_real[ok], axis=1) / np.linalg.norm(h_real[ok], axis=1)
P(f"length of (h_sum - h_real) / length of h_real: {q(err)}")
P("levels:            real state                      sum over slices                 sum minus real")
for nm in ("L4", "L5", "xstar"):
    P(f"   ({nm:5s} - S)/M  {q((lr[nm] - So) / Mo)}   {q((ls[nm] - So) / Mo)}   {q((ls[nm] - lr[nm]) / Mo)}")
P(f"   no xstar below L4: real {np.isnan(lr['xstar']).mean():.3f}, sum {np.isnan(ls['xstar']).mean():.3f}")
P("")
P("remembered values (c - S)/M:      real state                      sum over slices                 sum minus real")
L5r = lr["L5"][:, None]
cats = [("maximum", rank == 1), ("runner-up", rank == 2),
        ("third or lower, value above real L5", (rank >= 3) & (preo > L5r)),
        ("third or lower, value below real L5, positive", (rank >= 3) & (preo <= L5r) & (preo > 0)),
        ("zero inputs", preo == 0)]
for nm, m in cats:
    a, b = ((Cr - So[:, None]) / Mo[:, None])[m], ((Cs - So[:, None]) / Mo[:, None])[m]
    P(f"   {nm:46s} n {m.sum():6d}  {q(a)}   {q(b)}   {q(b - a)}")
m = (rank >= 3) & (preo > L5r)
P("   for the third-or-lower inputs above L5: remembered minus true value, (c - x)/M")
P(f"      real {q(((Cr - preo) / Mo[:, None])[m])}    sum over slices {q(((Cs - preo) / Mo[:, None])[m])}")
dist = ((So[:, None] - preo) / Mo[:, None])[m]
over = ((Cs - Cr) / Mo[:, None])[m]
good = np.isfinite(over)
sl = np.polyfit(dist[good], over[good], 1)
P(f"      (sum - real) against the input's distance below S: slope {sl[0]:.2f}, intercept {sl[1]:.3f}, "
  f"correlation {np.corrcoef(dist[good], over[good])[0, 1]:.2f}")
P("   the same split by whether the input arrived before or after the later of the top two:")
late = np.maximum(order[ok][:, 0], order[ok][:, 1])[:, None]
for nm, mm in (("arrived after both", m & (np.arange(T)[None, :] > late)), ("arrived before the later one", m & (np.arange(T)[None, :] < late))):
    P(f"      {nm:30s} n {mm.sum():6d}: real (c - x)/M {q(((Cr - preo) / Mo[:, None])[mm])}   sum {q(((Cs - preo) / Mo[:, None])[mm])}")
# added after juniper_13: the newest input (age 1) has not yet passed neuron 5, so the test of guess (c) is on inputs
# that are at least two steps old (their neuron-5 step was computed slice by slice)
P("   third-or-lower inputs above L5 that arrived after both of the top two, by age and by distance below S:")
P("      age for the next input | (S - x)/M      n     real (c - x)/M              sum (c - x)/M               (sum - real)/(S - x)")
later = m & (np.arange(T)[None, :] > late)
dd = (So[:, None] - preo) / Mo[:, None]
for nm_age, mm_age in (("1 (newest)", age == 1), ("2 or more ", age >= 2)):
    for a, b in ((0.0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4)):
        kk = later & mm_age & (dd >= a) & (dd < b)
        if kk.sum() < 40:
            continue
        ratio = ((Cs - Cr) / (So[:, None] - preo))[kk]
        P(f"      {nm_age}              [{a:4.2f}, {b:4.2f})  {kk.sum():5d}   {q(((Cr - preo) / Mo[:, None])[kk])}   "
          f"{q(((Cs - preo) / Mo[:, None])[kk])}   {np.nanmedian(ratio):6.2f}")
P("")
# which old input is on top (largest remembered value), real against sum
top_r = np.nanargmax(np.where(np.isfinite(Cr), Cr, -np.inf), 1)
top_s = np.nanargmax(np.where(np.isfinite(Cs), Cs, -np.inf), 1)
ru = np.argmax(rank == 2, 1); mx = np.argmax(rank == 1, 1)
P("old input with the largest remembered value:   real state / sum over slices")
P(f"   the runner-up: {np.mean(top_r == ru):.3f} / {np.mean(top_s == ru):.3f};   the maximum: {np.mean(top_r == mx):.3f} / {np.mean(top_s == mx):.3f};"
  f"   another: {np.mean((top_r != ru) & (top_r != mx)):.3f} / {np.mean((top_s != ru) & (top_s != mx)):.3f}")
close = (So - T3[ok]) < 0.15 * Mo
P(f"   when the third is within 0.15 M of the runner-up ({close.sum()} states): runner-up on top {np.mean((top_r == ru)[close]):.3f} / "
  f"{np.mean((top_s == ru)[close]):.3f}; another old input {np.mean(((top_r != ru) & (top_r != mx))[close]):.3f} / "
  f"{np.mean(((top_s != ru) & (top_s != mx))[close]):.3f}")
P(f"   with the maximum left out: runner-up above every other old input: real {np.mean(np.nanargmax(np.where(np.isfinite(Cr) & (rank != 1), Cr, -np.inf), 1) == ru):.3f}"
  f" / sum {np.mean(np.nanargmax(np.where(np.isfinite(Cs) & (rank != 1), Cs, -np.inf), 1) == ru):.3f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_12_slices.txt").write_text(txt + "\n", encoding="utf-8")
