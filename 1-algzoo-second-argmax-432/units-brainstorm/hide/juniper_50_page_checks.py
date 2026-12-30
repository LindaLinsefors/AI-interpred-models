"""Juniper, 2026-12-30.  Three checks of sentences in Runner's page what_it_remembers.md (version of 16:14), my own code.

a. 'r_i is the next input that would get the same score as x_i.'  The page's r is the linear reading (one more input of 0).
   How far is it from the true crossing value (bisection), for the maximum and for the runner-up?
b. 'A new runner-up: the maximum rises by as much as the runner-up did if the maximum is at most three steps old, and by half to
   two thirds of that if it is older.'  Rise of the maximum's remembered value against (x - S), by the maximum's age.
c. 'An input halfway between S and M lets about half of the hidden part out, and this lifts whichever input the pointer points at.
   If that is the maximum, it stays below the new input.  If it is the runner-up, it often ends up above.'  (My explanation, sent
   to Lyra at 14:26, never tested.)  Test: with only the pointer (clock mode) taken from the history with the two exchanged,
   who is named after the halfway input, by the age of the input the pointer then points at?  My dent law says an input halfway
   lifts the pointed-at input only if that input is at most about 4 steps old.
Guesses written before running (16:18):
 a. the two differ by less than 0.01 M in at least 90% of the cases where the crossing exists.
 b. slope about 1.0 for a maximum 1 to 3 steps old, 0.2 to 0.5 for 5 or more.
 c. pointer from B: the halfway input loses to the pointed-at input in over half of the pairs when that input is at most 4 steps
    old at the probe, in under 15% when it is 6 or more.  The same with only the list from B, by the age of A's maximum.
Output: juniper_50_page_checks.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, sample, step
import modes as md

out = []
P = out.append

# ---- a, b: from the units data
d = np.load(HERE / "juniper_30_units_data.npz")
X, V, R, TOP = d["X"], d["V"], d["R"], d["TOP"]
n = len(X); idx = np.arange(n)
da = {"maximum": [], "runner-up": []}
for t in range(3, 10):
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    ok = S > 0.2 * M
    for name, p in (("maximum", pM), ("runner-up", pS)):
        g = ok & (p < t)                                           # at least one step old
        da[name].append(np.column_stack([(V[idx, t, p] - R[idx, t, p]) / M, np.isfinite(R[idx, t, p])])[g])
P("a. linear reading minus crossing value, in units of M (inputs at least one step old, steps 3..9, S > 0.2 M)")
for name, v in da.items():
    v = np.concatenate(v)
    e = v[v[:, 1] > 0, 0]
    P(f"   {name:10s}: crossing exists in {np.mean(v[:, 1]):.3f};  |difference| below 0.01 M in {np.mean(np.abs(e) < 0.01):.3f}, below 0.03 M in {np.mean(np.abs(e) < 0.03):.3f};"
      f"  mean {np.mean(e):+.4f}, rms {np.sqrt(np.mean(e ** 2)):.4f}, 5% and 95%: {np.quantile(e, 0.05):+.3f}, {np.quantile(e, 0.95):+.3f}")

P("\nb. a new runner-up x (S < x < neuron 4's level) at step t+1: rise of the maximum's remembered value against the rise x - S; slope through zero")
P("   maximum's age at that step |  one step after  |  two steps after (next input below the floor)  |  pairs")
rows = []
for t in range(3, 8):
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    x = X[:, t + 1]
    g = (S > 0.2 * M) & (x > S) & (x < TOP[:, t]) & (x < M)
    low2 = X[:, t + 2] < d["F"][:, t + 1]
    rows.append(np.column_stack([np.full(n, t + 1) - pM, x - S, V[idx, t + 1, pM] - V[idx, t, pM], V[idx, t + 2, pM] - V[idx, t, pM], low2, M])[g])
r = np.concatenate(rows)
for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 8), (1, 3), (4, 8), (5, 8)):
    g = (r[:, 0] >= lo) & (r[:, 0] <= hi)
    g2 = g & (r[:, 4] > 0)
    P(f"   {str(lo) if lo == hi else str(lo) + ' to ' + str(hi):>8s} steps old        |  {(r[g, 1] @ r[g, 2]) / (r[g, 1] @ r[g, 1]):5.2f}           |  {(r[g2, 1] @ r[g2, 3]) / (r[g2, 1] @ r[g2, 1]):5.2f}"
      f"                                         |  {int(g.sum())}, {int(g2.sum())}")

# ---- c: transplant of the pointer or of the list, then an input halfway
ORD = md.ORD


def proj(names):
    Q = np.zeros((16, 16))
    for nm in names:
        Pm = np.outer(md.RIGHT[nm], md.LEFT[nm])
        Q[np.ix_(ORD, ORD)] += 2 * Pm.real if md.IS_COMPLEX[nm] else Pm.real
    return Q


QP, QL = proj(["clock"]), proj(["short", "h2", "h3", "alt"])
T = 9
Z = sample(120_000, seed=1341)[:, :T]
m = len(Z); jd = np.arange(m)
order = np.argsort(-Z, 1)
pm, ps = order[:, 0], order[:, 1]
Mz, Sz = Z[jd, pm], Z[jd, ps]
ZB = Z.copy(); ZB[jd, pm], ZB[jd, ps] = Sz, Mz


def run(Y):
    h = np.zeros((len(Y), 16))
    for t in range(T):
        h = step(h, Y[:, t])
    return h


hA, hB = run(Z), run(ZB)
calm = (hA[:, [4, 5, 9]].max(1) == 0) & (hB[:, [4, 5, 9]].max(1) == 0) & (Sz > 0.2 * Mz) & (np.maximum(pm, ps) <= T - 3)
x = Sz + 0.5 * (Mz - Sz)
P("\nc. next input halfway between S and M after a transplant (calm pairs, 9 inputs read).  Share of pairs: the new input is named | the input the pointer points at is named | the other of the two")
for name, Q, point in (("only the pointer from B", QP, ps), ("only the list from B", QL, pm)):
    hmix = hA + (hB - hA) @ Q.T
    clean = calm & (hmix.min(1) >= 0)
    ans = (step(np.maximum(hmix, 0), x) @ U.T).argmax(1)
    other = np.where(point == pm, ps, pm)
    P(f"   {name}; the pointer then points at A's {'runner-up' if point is ps else 'maximum'}")
    for sel_name, sel in (("all calm pairs, negative activities set to 0", calm), ("pairs whose mixed state has no negative activity", clean)):
        P(f"      {sel_name} ({int(sel.sum())}): {np.mean(ans[sel] == 9):.2f} | {np.mean(ans[sel] == point[sel]):.2f} | {np.mean(ans[sel] == other[sel]):.2f}")
        for a in range(3, 10):
            g = sel & (T - point == a)
            if g.sum() > 150:
                P(f"         pointed-at input {a} steps old at the probe: {np.mean(ans[g] == 9):.2f} | {np.mean(ans[g] == point[g]):.2f} | {np.mean(ans[g] == other[g]):.2f}   ({int(g.sum())})")
ansA = (step(hA, x) @ U.T).argmax(1)
P(f"   nothing exchanged: {np.mean(ansA[calm] == 9):.2f} | maximum {np.mean(ansA[calm] == pm[calm]):.2f} | runner-up {np.mean(ansA[calm] == ps[calm]):.2f};  by the maximum's age at the probe: "
  + " ".join(f"{a}: {np.mean(ansA[calm & (T - pm == a)] == 9):.2f}" for a in range(3, 10) if (calm & (T - pm == a)).sum() > 150))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_50_page_checks.txt").write_text(txt + "\n", encoding="utf-8")
