"""Juniper, 2026-12-30 (units brainstorm). The state described by what its readers compare the next input with.

For a state h_(t-1) (inputs x_0..x_(t-1) read), every quantity below is a value of the NEXT input x_t, so all are in
input units and each has the same definition at every step:
  L4            x_t above this: neuron 4 fires at step t
  L7 L1 L6 L8   x_t above this: that comparator is off at step t
  L5            x_t above this: neuron 5 fires at step t+1 (with x_(t+1) = 0)
  L9            x_t above this: neuron 9 fires at step t+1
  xstar         x_t above this (and below L4): the network names x_t at step t
  c(s)          'claimed value' of the old input x_s: x_t above this (and below L4): the score of x_t at step t is above
                the score of x_s
All found by bisection (every one is the first crossing of a piecewise linear function of x_t).

Printed: where the levels sit relative to M and S (largest and second largest of x_0..x_(t-1)), and how the claimed
values relate to the true values of the old inputs.
Guesses before running: xstar is S within a few % of M; c(runner-up) = xstar; c(third) is close to the third value
(sd about 0.1 M); the maximum's claimed value is below S; inputs outside the top three have claimed values that do not
follow their true values (a common floor instead).
Output: juniper_06_levels.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w   # noqa: E402

N = 60_000
X = sample(N, seed=1232)
out = []
P = out.append


def step(h, x):
    return np.maximum(h @ W.T + x[:, None] * w, 0)


def first_crossing(cond, lo, hi, it=45):
    """cond(x) -> bool array; assumed False at lo, True at hi where a crossing exists. Returns hi (nan if cond(hi) False)."""
    ok = cond(hi) & ~cond(lo)
    lo, hi = lo.copy(), hi.copy()
    for _ in range(it):
        mid = (lo + hi) / 2
        c = cond(mid)
        hi = np.where(c, mid, hi)
        lo = np.where(c, lo, mid)
    return np.where(ok, hi, np.nan)


rows = []          # per-state records
slots = []         # per (state, old input) records
h = np.zeros((N, 16))
for t in range(10):
    if t >= 3:
        hist = X[:, :t]
        srt = np.sort(hist, 1)[:, ::-1]
        M, S, T3 = srt[:, 0], srt[:, 1], srt[:, 2]
        order = np.argsort(-hist, 1)
        aM, aS = t - order[:, 0], t - order[:, 1]
        lo = np.full(N, -6.0)
        hi = np.full(N, 8.0)
        L = {}
        L[4] = first_crossing(lambda x: step(h, x)[:, 4] > 0, lo, hi)
        for n in (7, 1, 6, 8):
            L[n] = first_crossing(lambda x, n=n: step(h, x)[:, n] <= 0, lo, hi)
        zero = np.zeros(N)
        L[5] = first_crossing(lambda x: step(step(h, x), zero)[:, 5] > 0, lo, hi)
        L[9] = first_crossing(lambda x: step(step(h, x), zero)[:, 9] > 0, lo, hi)
        top = L[4] - 1e-9                                      # just below neuron 4's threshold
        sc = lambda x: step(h, x) @ U.T
        xs = first_crossing(lambda x: sc(x).argmax(1) == 9, lo, top)
        rows.append(dict(t=np.full(N, t), M=M, S=S, T=T3, aM=aM, aS=aS, xs=xs, **{f"L{n}": L[n] for n in L}))
        for s_ in range(t):
            row = 9 - (t - s_)
            c = first_crossing(lambda x, row=row: sc(x)[:, 9] >= sc(x)[:, row], lo, top)
            never = ~(sc(top)[:, 9] >= sc(top)[:, row])
            rank = (hist > hist[:, [s_]]).sum(1) + 1
            slots.append(dict(t=np.full(N, t), age=np.full(N, t - s_), x=hist[:, s_], rank=rank, c=c, never=never,
                              M=M, S=S, T=T3, aM=aM, aS=aS))
    h = step(h, X[:, t])

R = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
Sl = {k: np.concatenate([r[k] for r in slots]) for k in slots[0]}
pos = (R["S"] > 0)
gap = R["M"] - R["S"]


def q(v):
    v = v[np.isfinite(v)]
    return f"{np.median(v):6.2f} [{np.quantile(v, 0.1):6.2f}, {np.quantile(v, 0.9):6.2f}]"


P(f"{N} N(0,1) sequences, states before steps t = 3..9 with S > 0 ({pos.sum()} states).")
P("1. Levels in bracket coordinates rho = (level - S) / (M - S): 0 = at the runner-up, 1 = at the maximum.")
P("   median [10%, 90%], over states whose gap M - S is above 0.2 M")
big = pos & (gap > 0.2 * R["M"])
for name in ("L4", "L7", "L1", "L6", "L8", "L9", "L5", "xs"):
    P(f"   {name:5s} " + q(((R[name] - R['S']) / gap)[big]))
P("   the same by the age of the maximum (median only)")
P("   aM     " + " ".join(f"{a:6d}" for a in range(1, 10)))
for name in ("L4", "L7", "L1", "L6", "L8", "L5", "xs"):
    P(f"   {name:5s}  " + " ".join(
        f"{np.nanmedian(((R[name] - R['S']) / gap)[big & (R['aM'] == a)]):6.2f}" for a in range(1, 10)))
P("")
P("2. xstar and neuron 5's level against S, as a ratio to S (states with S > 0.2 M): median [10%, 90%]")
ok = pos & (R["S"] > 0.2 * R["M"])
P("   xstar / S " + q((R["xs"] / R["S"])[ok]) + f"     share of states with no xstar below L4: {np.isnan(R['xs'][ok]).mean():.3f}")
P("   L5 / S    " + q((R["L5"] / R["S"])[ok]))
P("   (xstar - S) / M: " + q(((R["xs"] - R["S"]) / R["M"])[ok]) + f"   sd {np.nanstd(((R['xs'] - R['S']) / R['M'])[ok]):.3f}")
P("   by age of the runner-up, (xstar - S)/M median and sd:")
for a in range(1, 10):
    v = ((R["xs"] - R["S"]) / R["M"])[ok & (R["aS"] == a)]
    P(f"      aS = {a}: {np.nanmedian(v):6.3f}  sd {np.nanstd(v):.3f}   n {np.isfinite(v).sum()}")
P("")

P("3. Claimed values of the old inputs, states with S > 0.2 M. (c - x)/M for an input of true value x.")
okS = (Sl["S"] > 0.2 * Sl["M"])
for label, m in (("runner-up", Sl["rank"] == 2), ("third", (Sl["rank"] == 3) & (Sl["T"] > 0)),
                 ("third, T < 0", (Sl["rank"] == 3) & (Sl["T"] <= 0)), ("rank 4+", Sl["rank"] >= 4),
                 ("maximum", Sl["rank"] == 1)):
    mm = okS & m
    c, x, Mm, Ss = Sl["c"][mm], Sl["x"][mm], Sl["M"][mm], Sl["S"][mm]
    P(f"   {label:13s} n {mm.sum():7d}  never beaten below L4: {Sl['never'][mm].mean():.3f}   (c - x)/M {q((c - x) / Mm)}"
      f"   (c - S)/M {q((c - Ss) / Mm)}")
P("   by age of the input (median of (c - S)/M), ages 1..9:")
for label, m in (("runner-up", Sl["rank"] == 2), ("third", Sl["rank"] == 3), ("rank 4+", Sl["rank"] >= 4),
                 ("maximum", Sl["rank"] == 1)):
    P(f"   {label:13s} " + " ".join(
        f"{np.nanmedian(((Sl['c'] - Sl['S']) / Sl['M'])[okS & m & (Sl['age'] == a)]):6.2f}" for a in range(1, 10)))
P("")
P("4. Do the claimed values of inputs outside the top two follow their true values?  states with S > 0.2 M, age >= 2")
for label, m in (("third", Sl["rank"] == 3), ("rank 4", Sl["rank"] == 4), ("rank 5+", Sl["rank"] >= 5)):
    mm = okS & m & (Sl["age"] >= 2) & np.isfinite(Sl["c"])
    xr = ((Sl["x"] - Sl["S"]) / Sl["M"])[mm]
    cr = ((Sl["c"] - Sl["S"]) / Sl["M"])[mm]
    slope = np.polyfit(xr, cr, 1)
    P(f"   {label:8s} n {mm.sum():7d}: corr {np.corrcoef(xr, cr)[0, 1]:.2f}, slope {slope[0]:.2f}, intercept {slope[1]:.2f}")
    # by how far below S the true value is
    edges = [-9, -2, -1, -0.5, -0.3, -0.2, -0.1, -0.05, 0]
    line = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (xr >= a) & (xr < b)
        if k.sum() > 200:
            line.append(f"[{a:5.2f},{b:5.2f}): {np.median(cr[k]):6.2f}")
    P("      median (c - S)/M by (x - S)/M: " + "  ".join(line))

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_06_levels.txt").write_text(txt + "\n", encoding="utf-8")
