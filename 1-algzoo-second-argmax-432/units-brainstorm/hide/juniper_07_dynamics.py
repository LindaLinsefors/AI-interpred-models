"""Juniper, 2026-12-30 (units brainstorm). What one step does to the 'claimed values' of the old inputs.

Claimed value c(s) of an old input x_s, for a state: the smallest value of the NEXT input at which the next input's
score is above the score of x_s (searched below neuron 4's threshold L4). Input units.  xstar = the largest of them
that is reached (the next input is named above it).  L5 = the next input above which neuron 5 fires one step later.

For states before step t (t = 3..8), with M, S the top two of x_0..x_(t-1), S > 0.2 M: read the real x_t, then compare
c after the step with c before, for the old maximum, old runner-up, old third and the rest; and look at the claimed
value the new input itself has one step later.
Kinds of step (by where x_t fell):  low: x_t < L5 and < S;  contender: L5 < x_t < S;  new runner-up: S < x_t < M
without neuron 4 firing;  false firing: S < x_t < M and neuron 4 fires;  new maximum: x_t > M.

Guesses before running: in 'low' and 'contender' steps the runner-up's claimed value moves by less than 0.03 M (sd);
a new input between L5 and M is remembered at its own value one step later (within 0.05 M);
an input below L5 gets a claimed value near L5, not near its own value;
at a new maximum the old maximum's claimed value becomes its true value (within 0.05 M) and the new maximum's
claimed value is a little below the new runner-up.
Output: juniper_07_dynamics.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w   # noqa: E402

N = 40_000
X = sample(N, seed=1233)
out = []
P = out.append


def step(h, x):
    return np.maximum(h @ W.T + x[:, None] * w, 0)


def first_crossing(cond, lo, hi, it=45):
    ok = cond(hi) & ~cond(lo)
    lo, hi = lo.copy(), hi.copy()
    for _ in range(it):
        mid = (lo + hi) / 2
        c = cond(mid)
        hi = np.where(c, mid, hi)
        lo = np.where(c, lo, mid)
    return np.where(ok, hi, np.nan)


def levels(h, n_old):
    """L4, L5, and claimed values of the n_old most recent inputs (column j = input of age j+1)."""
    lo = np.full(len(h), -6.0)
    hi = np.full(len(h), 8.0)
    L4 = first_crossing(lambda x: step(h, x)[:, 4] > 0, lo, hi)
    zero = np.zeros(len(h))
    L5 = first_crossing(lambda x: step(step(h, x), zero)[:, 5] > 0, lo, hi)
    top = L4 - 1e-9
    sc = lambda x: step(h, x) @ U.T
    C = np.full((len(h), n_old), np.nan)
    for j in range(n_old):
        row = 9 - (j + 1)
        C[:, j] = first_crossing(lambda x, row=row: sc(x)[:, 9] >= sc(x)[:, row], lo, top)
    return L4, L5, C


rec = []
h = np.zeros((N, 16))
for t in range(9):
    if t >= 3:
        hist = X[:, :t]
        order = np.argsort(-hist, 1)
        srt = np.take_along_axis(hist, order, 1)
        M, S = srt[:, 0], srt[:, 1]
        L4, L5, C0 = levels(h, t)                       # ages 1..t  <-> inputs t-1 .. 0
        xt = X[:, t]
        h1 = step(h, xt)
        fired4 = h1[:, 4] > 0
        _, L5b, C1 = levels(h1, t + 1)                  # ages 1..t+1 <-> inputs t .. 0
        # claimed value of input s before: C0[:, t-1-s]; after: C1[:, t-s]
        before = C0[:, ::-1]                            # column s = input s
        after = C1[:, ::-1][:, :t]                      # column s = input s (s < t)
        new_c = C1[:, 0]
        rank = np.argsort(order, 1) + 1                 # rank of input s among old inputs
        kind = np.where(xt > M, 4, np.where(xt > S, np.where(fired4, 3, 2), np.where(xt > L5, 1, 0)))
        rec.append(dict(M=M, S=S, T=srt[:, 2], xt=xt, L4=L4, L5=L5, L5b=L5b, kind=kind, new_c=new_c,
                        before=np.pad(before, ((0, 0), (0, 9 - t)), constant_values=np.nan),
                        after=np.pad(after, ((0, 0), (0, 9 - t)), constant_values=np.nan),
                        rank=np.pad(rank, ((0, 0), (0, 9 - t)), constant_values=99),
                        xs=np.pad(hist, ((0, 0), (0, 9 - t)), constant_values=np.nan),
                        age=np.pad(np.tile(t - np.arange(t), (N, 1)), ((0, 0), (0, 9 - t)), constant_values=99)))
    h = step(h, X[:, t])

R = {k: np.concatenate([r[k] for r in rec]) for k in rec[0]}
ok = R["S"] > 0.2 * R["M"]
KIND = ["low (x_t < L5, < S)", "contender (L5 < x_t < S)", "new runner-up (S < x_t < M, neuron 4 silent)",
        "false firing (S < x_t < M, neuron 4 fires)", "new maximum (x_t > M)"]


def q(v):
    v = v[np.isfinite(v)]
    if len(v) < 50:
        return "      (few)        "
    return f"{np.median(v):6.3f} [{np.quantile(v, 0.1):6.3f}, {np.quantile(v, 0.9):6.3f}]"


P(f"{N} N(0,1) sequences, steps t = 3..8, states with S > 0.2 M: {ok.sum()} steps. All in units of the old maximum M.")
P("change of an old input's claimed value over the step: median [10%, 90%]; in brackets the share with no value after")
for k, name in enumerate(KIND):
    m = ok & (R["kind"] == k)
    P(f"--- {name}: {m.sum()} steps ({100 * m.sum() / ok.sum():.1f}%)")
    Mm = R["M"][m][:, None]
    d = (R["after"][m] - R["before"][m]) / Mm
    for label, sel in (("old maximum", R["rank"][m] == 1), ("old runner-up", R["rank"][m] == 2),
                       ("old third", R["rank"][m] == 3), ("rank 4+, age >= 2", (R["rank"][m] >= 4) & (R["rank"][m] < 99)
                                                          & (R["age"][m] >= 2))):
        lost = np.isnan(R["after"][m][sel]) & np.isfinite(R["before"][m][sel])
        P(f"    {label:18s} change {q(d[sel])}   ({lost.mean():.3f})")
    # where the old ones end up, relative to their true values
    for label, sel in (("old maximum", R["rank"][m] == 1), ("old runner-up", R["rank"][m] == 2),
                       ("old third", R["rank"][m] == 3)):
        v = ((R["after"][m] - R["xs"][m]) / Mm)[sel]
        P(f"    {label:18s} after the step, claimed - true value: {q(v)}")
    nc = (R["new_c"][m] - R["xt"][m]) / R["M"][m]
    P(f"    the new input, one step later: claimed - true value {q(nc)}   (no value: {np.isnan(R['new_c'][m]).mean():.3f})")
    if k == 0:
        P(f"        its claimed value against L5 before the step: {q((R['new_c'][m] - R['L5'][m]) / R['M'][m])}; "
          f"against S: {q((R['new_c'][m] - R['S'][m]) / R['M'][m])}")
    if k == 4:
        newS = R["M"][m]
        P(f"        its claimed value against the new runner-up (= old maximum): {q((R['new_c'][m] - newS) / newS)}")
    P(f"    neuron 5's level: before/S {q(R['L5'][m] / R['S'][m])}  after/(new S) "
      f"{q(R['L5b'][m] / np.sort(np.c_[R['M'][m], R['S'][m], R['xt'][m]], 1)[:, 1])}")
P("")
# how the new input's remembered value depends on where it fell, for inputs below S
m = ok & (R["kind"] <= 1)
u = ((R["xt"] - R["L5"]) / R["M"])[m]
v = ((R["new_c"] - R["L5"]) / R["M"])[m]
P("new input below S: its claimed value one step later, minus L5, against its own value minus L5 (units of M)")
edges = [-9, -1.5, -1, -0.6, -0.3, -0.15, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
for a, b in zip(edges[:-1], edges[1:]):
    kk = (u >= a) & (u < b) & np.isfinite(v)
    if kk.sum() > 100:
        P(f"   x_t - L5 in [{a:5.2f}, {b:5.2f}): median claimed - L5 = {np.median(v[kk]):6.3f}   "
          f"[{np.quantile(v[kk], 0.1):6.3f}, {np.quantile(v[kk], 0.9):6.3f}]  n {kk.sum()}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_07_dynamics.txt").write_text(txt + "\n", encoding="utf-8")
