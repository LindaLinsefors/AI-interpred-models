"""Juniper, 2026-12-30.  Checks of the rebuilt page what_it_remembers.md (version of 16:28), section 3, with my own code and
on inputs as they occur (Runner's numbers are for calm states and a next input of 1.5 M).

a. 'A larger input switches off all four comparators (96%); the input with the smallest deficit is named (99%).'
   Mine on natural new maxima: all four off in 90%, smallest deficit named in 94%.  Who is named in the rest?
   Guess: mostly the new maximum itself, when it exceeds the old one only slightly (the old maximum's score against the newest is
   -62 deficit + 56 (x - top), which is negative for a small excess if the deficit is above zero).
b. 'At a new maximum the other old inputs' remembered values change by the amount the curve had taken off (corr 0.98, slope 1.00).'
   Change of the remembered value of every old input but the old maximum, against (M - ceiling) and against (top - ceiling).
   Guess: slope 0.9 to 1.1 and correlation above 0.95 with M; top (neuron 4's level) no better than M.
c. Equation (3): ceiling = M - A (M - S) cos(43 deg (a_i - a_M)).  A and what it leaves, on my states; and the same with the
   places younger and older than the maximum fitted separately (my table by d showed an asymmetry).
   Guess: A between 1.2 and 1.3, 10 to 15% left; younger places need a smaller A than older ones by at least 0.2.
Output: juniper_53_page_checks2.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, step, w

BELT = [0, 3, 10, 11, 12, 13, 14, 15, 2]
COMP = [7, 1, 6, 8]
d_ = np.load(HERE / "juniper_30_units_data.npz")
X, H, V, TH, TOP, ANS = (d_[k] for k in ("X", "H", "V", "TH", "TOP", "ANS"))
n = len(X); idx = np.arange(n)
zero = np.zeros(n)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
out = []
P = out.append

# ---- a
tot = np.zeros(6)
by_ex = {k: np.zeros(4) for k in ("excess under 0.05 M", "0.05 to 0.2 M", "0.2 to 0.5 M", "over 0.5 M")}
rows_b = []
for t in range(3, 9):
    h1 = step(H[:, t], zero)
    x = X[:, t + 1]
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    deficit = np.full((n, t + 1), np.nan); ceil = deficit.copy()
    for i in range(t + 1):
        a = t - i + 1
        dU = (U[9 - a] - U[9]) / beta[a]
        deficit[:, i] = -(h1[:, BELT] @ dU[BELT] + h1[:, [5, 9]] @ dU[[5, 9]])
        ceil[:, i] = h1[:, COMP] @ dU[COMP]
    low = deficit.argmin(1)
    ans = ANS[:, t + 1]
    newmax = (x > M) & (S > 0.2 * M)
    alloff = newmax & (x[:, None] > TH[:, t]).all(1) & (x > TOP[:, t])
    g = alloff
    miss = g & (ans != low)
    tot += [newmax.sum(), g.sum(), miss.sum(), (miss & (ans == t + 1)).sum(), (miss & (ans == pM)).sum(), (miss & (ans == pS)).sum()]
    ex = (x - M) / M
    for (name, v), (lo, hi) in zip(by_ex.items(), ((0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 99))):
        s = g & (ex >= lo) & (ex < hi)
        v += [s.sum(), (s & (ans == low)).sum(), (s & (ans == t + 1)).sum(), (s & (ans == pM)).sum()]
    # ---- b: change of the remembered values of the other old inputs (ages 1..7 in the state, so both readings exist)
    if t <= 7:
        for i in range(max(0, t - 6), t):
            ok = g & (i != pM) & np.isfinite(V[:, t + 1, i]) & np.isfinite(V[:, t, i])
            rows_b.append(np.column_stack([V[:, t + 1, i] - V[:, t, i], M - ceil[:, i], TOP[:, t] - ceil[:, i], M, i == pS])[ok])
P("a. natural new maxima (steps 4..9, runner-up before above 0.2 of the maximum)")
P(f"   all four comparators off (and the input above neuron 4's level): {tot[1] / tot[0]:.3f} of {int(tot[0])}")
P(f"   of those, the network does not name the smallest deficit in {tot[2] / tot[1]:.3f}; then it names the new maximum itself in {tot[3] / tot[2]:.2f}, the old maximum in {tot[4] / tot[2]:.2f}, the old runner-up in {tot[5] / tot[2]:.2f}")
P("   by how far the new maximum exceeds the old one:  share naming the smallest deficit | the new maximum itself | the old maximum (right) | steps")
for name, v in by_ex.items():
    P(f"      {name:22s}: {v[1] / v[0]:.3f} | {v[2] / v[0]:.3f} | {v[3] / v[0]:.3f} | {int(v[0])}")

# ---- b
r = np.concatenate(rows_b)
P("\nb. at those steps, old inputs other than the old maximum: change of the remembered value against what the ceiling was below a level")
for name, col in (("M - ceiling", 1), ("top - ceiling (top = neuron 4's level)", 2)):
    y, z = r[:, 0] / r[:, 3], r[:, col] / r[:, 3]
    A = np.column_stack([z, np.ones(len(z))])
    co = np.linalg.lstsq(A, y, rcond=None)[0]
    P(f"   {name:40s}: correlation {np.corrcoef(y, z)[0, 1]:.3f}, slope {co[0]:.2f}, offset {co[1]:+.3f} M;  rms of [change - ({name})] = {np.sqrt(np.mean((y - z) ** 2)):.3f} M;  sd of the change {np.std(y):.3f} M   ({len(y)} inputs)")
ru = r[:, 4] > 0
P(f"   the old runner-up alone: correlation with M - ceiling {np.corrcoef(r[ru, 0], r[ru, 1])[0, 1]:.3f}, rms of the difference {np.sqrt(np.mean(((r[ru, 0] - r[ru, 1]) / r[ru, 3]) ** 2)):.3f} M")

# ---- c
rows = []
for t in range(3, 10):
    h1 = step(H[:, t], zero)
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[idx, pM], X[idx, pS]
    aM = t - pM
    for a in range(2, min(t + 2, 9)):
        pos = t - (a - 1)
        ceil = h1[:, COMP] @ ((U[9 - a] - U[9])[COMP] / beta[a])
        ok = (S > 0.2 * M) & (aM >= 2)
        rows.append(np.column_stack([(a - 1) - aM, (ceil - M) / M, (M - S) / M])[ok])
c = np.concatenate(rows)
d, y, L = c.T
P("\nc. ceiling - M = -A (M - S) cos(42.75 deg d), d = place's age minus the maximum's age; maxima at least 2 steps old; reading ages 2..8")
for name, g in (("all places", np.ones(len(d), bool)), ("places other than the maximum's", d != 0), ("younger than the maximum (d < 0)", d < 0), ("older (d > 0)", d > 0), ("the maximum's own (d = 0)", d == 0)):
    f = L[g] * np.cos(np.deg2rad(42.75) * d[g])
    A = -(f @ y[g]) / (f @ f)
    P(f"   {name:34s}: A = {A:.2f}, mean square of (ceiling - M) left {np.mean((y[g] + A * f) ** 2) / np.mean(y[g] ** 2):.3f}, rms error {np.sqrt(np.mean((y[g] + A * f) ** 2)):.3f} M   ({int(g.sum())})")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_53_page_checks2.txt").write_text(txt + "\n", encoding="utf-8")
