"""Juniper, 2026-12-15. Neuron 0 as a comparator two steps late: sweep the value of the input x_(t-2).

States at step t (5..9).  Before step t-2 the maximum is M_old and the runner-up S_old > 0.  The two newest inputs
x_(t-1), x_t are below S_old (selected, not altered).  The input at step t-2 is replaced by
    x = S_old + u (M_old - S_old),      u from -0.5 to 2.5,
so u < 0: below both, 0 < u < 1: a new runner-up, u > 1: a new maximum.  Steps t-2..t are recomputed for every u,
with the untouched network and with neuron 0's ReLU removed at step t only.
Read at step t: neuron 0's pre-activation; the score of the swept input minus the score of the old maximum; which input
the largest score is on.

PREDICTIONS, written before the first run (2026-12-15 15:20), after clip_effect.txt:
  R1. Neuron 0 switches off at u* within 0.1 of 1 (median) for every age e >= 2 of the old maximum at step t-2: its
      threshold on x_(t-2) is the old maximum.
  R2. Untouched network: the swept input's score minus the old maximum's rises with u below u = 1 and its slope above
      u = 1.2 is less than 20% of the slope on 0.2 < u < 0.8.  Without neuron 0's ReLU the slope above 1.2 is at least
      half the slope below.
  R3. For u in [1.3, 2]: the untouched network names the swept input (the new maximum; wrong) in < 5% of states; without
      neuron 0's ReLU in > 60%.

After the first run (kept as neuron0_sweep_first_run.txt): the table by u divided by (M_old - S_old) with no lower
bound on it, so its means were set by states with a tiny gap (a "clipped amount" of 22 where neuron 0 is off in 2% of
states).  Changed: the table and the slopes use states with 0.3 <= (M_old - S_old) / M_old <= 0.7 and e <= 5, in units
of M_old, and slopes are per unit of x, from each state's own difference between two values of u.  The u* table (R1)
is unchanged.

Added 15:30, after the second run: neuron 4's threshold on the same states (exact: -(W h_(t-3))[4] / w_4), as u, beside
neuron 0's; and for e = 6, 7, where neuron 0's threshold is below the old maximum, how often the largest score is on the
swept input when it is a new runner-up (0.4 <= u <= 0.9).  Guess for the latter, before running: the clip costs answers
there (the swept input is named less often with the ReLU than without).

Added 15:27 at Runner's suggestion: the same slopes for other ranges of (M_old - S_old) / M_old (0.1-0.3, 0.7-0.9),
so the reader sees whether they depend on the gap.  No prediction written.

Output: ../neuron0_sweep.txt.   Run: python -B neuron0_sweep.py   (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, run, sample, w                          # noqa: E402

N = 300_000
X = sample(N, seed=1234)
H = run(X)
US = np.linspace(-0.5, 2.5, 61)
out = [f"N(0,1), {N} sequences, seed 1234; states at t = 5..9 with S_old > 0 and x_(t-1), x_t < S_old.", ""]

acc = {k: np.zeros(len(US)) for k in ("n", "off", "pre", "d0", "d1", "sw0", "sw1", "om0", "om1", "or0", "or1", "c")}
ustar, eage, u4, e4 = [], [], [], []
late = {e: np.zeros(4) for e in (5, 6, 7)}                         # n, named swept untouched, without ReLU, neuron 0 off
IDX = {int(np.argmin(abs(US - v))): v for v in (0.2, 0.8, 1.3, 2.0)}
keep = {(k, i): [] for k in ("0", "1", "c", "x") for i in IDX}
BINS = {"0.1 to 0.3": (0.1, 0.3), "0.3 to 0.7": (0.3, 0.7), "0.7 to 0.9": (0.7, 0.9)}
keepb = {(b, k, i): [] for b in BINS for k in ("0", "1", "c", "x") for i in IDX}
for t in range(5, 10):
    o = np.argsort(X[:, :t - 2], 1); pM, pS = o[:, -1], o[:, -2]
    r = np.arange(N)
    Mo, So = X[r, pM], X[r, pS]
    sel = (So > 0) & (X[:, t - 1] < So) & (X[:, t] < So)
    idx = np.where(sel)[0]
    Mo, So, pM, pS = Mo[sel], So[sel], pM[sel], pS[sel]
    gap = Mo - So
    h3 = H[idx, t - 3]
    pre_u = np.zeros((len(US), len(idx)))
    u4.append((-(h3 @ W[4]) / w[4] - So) / gap); e4.append(t - 2 - pM)
    for i, u in enumerate(US):
        h = h3
        for s, xs in ((t - 2, So + u * gap), (t - 1, X[idx, t - 1]), (t, X[idx, t])):
            z = xs[:, None] * w + h @ W.T
            h = np.maximum(z, 0)
        h1 = h.copy(); h1[:, 0] = z[:, 0]                           # neuron 0 without its ReLU at step t
        pre_u[i] = z[:, 0]
        ri = np.arange(len(idx))
        res = []
        for hh in (h, h1):
            sc = hh @ U.T                                           # entry of the input at position p: index 9 - t + p
            sw = sc[:, 7]; om = sc[ri, 9 - t + pM]
            valid = sc[:, 9 - t:]                                   # existing entries, positions 0..t
            a = valid.argmax(1)                                     # position of the largest score
            res.append(((sw - om) / Mo, a == t - 2, a == pM, a == pS))
        mid = (gap / Mo >= 0.3) & (gap / Mo <= 0.7) & (t - 2 - pM <= 5)
        acc["n"][i] += mid.sum(); acc["off"][i] += (z[mid, 0] <= 0).sum(); acc["pre"][i] += (z[mid, 0] / Mo[mid]).sum()
        acc["c"][i] += (np.maximum(-z[mid, 0], 0) / Mo[mid]).sum()
        for k, (d, a_sw, a_om, a_or) in zip("01", res):
            acc["d" + k][i] += d[mid].sum(); acc["sw" + k][i] += a_sw[mid].sum(); acc["om" + k][i] += a_om[mid].sum(); acc["or" + k][i] += a_or[mid].sum()
            if i in IDX:
                keep[(k, i)].append(d[mid])
        if 0.4 - 1e-9 <= u <= 0.9 + 1e-9:
            for e in late:
                m_ = (t - 2 - pM == e) & (gap / Mo >= 0.3)
                late[e] += [m_.sum(), res[0][1][m_].sum(), res[1][1][m_].sum(), (z[m_, 0] <= 0).sum()]
        if i in IDX:
            for b, (lo, hi) in BINS.items():
                mb = (gap / Mo >= lo) & (gap / Mo <= hi) & (t - 2 - pM <= 5)
                keepb[(b, "0", i)].append(res[0][0][mb]); keepb[(b, "1", i)].append(res[1][0][mb])
                keepb[(b, "c", i)].append(np.maximum(-z[mb, 0], 0) / Mo[mb]); keepb[(b, "x", i)].append((So + u * gap)[mb] / Mo[mb])
        if i in IDX:
            keep[("c", i)].append(np.maximum(-z[mid, 0], 0) / Mo[mid]); keep[("x", i)].append((So + u * gap)[mid] / Mo[mid])
    # where neuron 0's pre-activation first crosses zero going down, by linear interpolation on the grid
    neg = pre_u <= 0
    first = neg.argmax(0)
    ok = neg.any(0) & (first > 0)
    j = first[ok]; cols = np.where(ok)[0]
    p0, p1 = pre_u[j - 1, cols], pre_u[j, cols]
    ustar.append(US[j - 1] + (US[j] - US[j - 1]) * p0 / (p0 - p1))
    eage.append((t - 2 - pM)[ok])
    out.append(f"t = {t}: {len(idx)} states; neuron 0 goes below zero somewhere on the sweep in {ok.mean():.3f}; already below zero at u = -0.5 in {neg[0].mean():.3f}")
ustar = np.concatenate(ustar); eage = np.concatenate(eage); u4 = np.concatenate(u4); e4 = np.concatenate(e4)
out.append("")
out.append("u* = where neuron 0 switches off, by e = age of the old maximum at step t-2 (1 = it arrived one step before the swept input)")
out.append("   e   states   quartiles of u* for neuron 0 (read at step t)  |  the same for neuron 4's threshold (read at step t-2)")
for e in range(1, 8):
    m = eage == e
    if m.sum() > 200:
        q = np.quantile(ustar[m], [.25, .5, .75]); q4 = np.quantile(u4[e4 == e], [.25, .5, .75])
        out.append(f"   {e}  {m.sum():7d}   {q[0]:.3f}  {q[1]:.3f}  {q[2]:.3f}                        |  {q4[0]:.3f}  {q4[1]:.3f}  {q4[2]:.3f}")
out.append("")
out.append("a new runner-up, 0.4 <= u <= 0.9, (M_old - S_old)/M_old >= 0.3: largest score at step t on the swept input (the right answer)")
for e, v in late.items():
    out.append(f"   e = {e}: neuron 0 off in {v[3] / v[0]:.3f}; right answer untouched {v[1] / v[0]:.3f}, without neuron 0's ReLU {v[2] / v[0]:.3f}")
out.append("")
out.append("by u (means over states with 0.3 <= (M_old - S_old)/M_old <= 0.7 and e <= 5; everything in units of M_old).  d = score of the swept input - score of the old maximum, at step t.")
out.append("     u   neuron 0 off  pre-activation   clipped amount |  d untouched   d without ReLU | largest score on: swept input / old maximum / old runner-up   untouched | without neuron 0's ReLU")
n = acc["n"]
for i, u in enumerate(US):
    if i % 3 == 0:
        out.append(f"  {u:+5.2f}     {acc['off'][i] / n[i]:.3f}       {acc['pre'][i] / n[i]:+7.2f}        {acc['c'][i] / n[i]:6.2f}     |   {acc['d0'][i] / n[i]:+7.2f}      {acc['d1'][i] / n[i]:+7.2f}      |"
                   f"   {acc['sw0'][i] / n[i]:.2f} / {acc['om0'][i] / n[i]:.2f} / {acc['or0'][i] / n[i]:.2f}   |   {acc['sw1'][i] / n[i]:.2f} / {acc['om1'][i] / n[i]:.2f} / {acc['or1'][i] / n[i]:.2f}")


K = {k: np.concatenate(v) for k, v in keep.items()}
ia, ib, ic, id_ = sorted(IDX)


def slope(k, lo, hi):
    return np.mean(K[(k, hi)] - K[(k, lo)]) / np.mean(K[("x", hi)] - K[("x", lo)])


out.append("")
out.append("slope per unit of x (both in units of M_old):         u from 0.2 to 0.8     u from 1.3 to 2.0")
out.append(f"   d, untouched                                          {slope('0', ia, ib):+7.2f}              {slope('0', ic, id_):+7.2f}")
out.append(f"   d, without neuron 0's ReLU                            {slope('1', ia, ib):+7.2f}              {slope('1', ic, id_):+7.2f}")
out.append(f"   clipped amount                                        {slope('c', ia, ib):+7.2f}              {slope('c', ic, id_):+7.2f}"
           "    (the weights: 0.913 * 12.06 + 1.424 * 1.48 = 13.12 through neurons 5 and 9, when x is above neuron 4's threshold)")
KB = {k: np.concatenate(v) for k, v in keepb.items()}
out.append("")
out.append("the same slopes, u from 1.3 to 2.0, by (M_old - S_old) / M_old (e <= 5):   states   d untouched   d without ReLU   clipped amount")
for b in BINS:
    sl = [np.mean(KB[(b, k, id_)] - KB[(b, k, ic)]) / np.mean(KB[(b, "x", id_)] - KB[(b, "x", ic)]) for k in ("0", "1", "c")]
    out.append(f"   {b}:   {len(KB[(b, 'x', ic)]):7d}     {sl[0]:+7.2f}        {sl[1]:+7.2f}          {sl[2]:+7.2f}")
(HERE.parent / "neuron0_sweep.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
