"""Juniper, 2026-12-30 (units brainstorm). Four checks on the 'levels' description.

1. Are 16 reading rows a coordinate system?  Rows: the nine score differences U[p] - U[9] (old input against newest),
   and the reading rows of neurons 4, 7, 1, 6, 8, 5, 9.  Singular values on real states.
2. A worked example: the reports' sequence, every level and every claimed value at every step.
3. The hand-over from neuron 5 to the satellites: change of the claimed value of the input that is one step old,
   over a step in which the next input is low (below L5 and below S).
4. The two main laws on uniform inputs (the training distribution):
   xstar against S, and the claimed value of a new input one step later against max(x_t, L5).
Output: juniper_09_checks.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, levels, sample, step, w

out = []
P = out.append


def q(v):
    v = v[np.isfinite(v)]
    return f"{np.median(v):6.3f} [{np.quantile(v, 0.1):6.3f}, {np.quantile(v, 0.9):6.3f}]"


# ---------- 1
X = sample(50_000, seed=1235)
h = np.zeros((len(X), 16)); Hs = []
for t in range(10):
    h = step(h, X[:, t])
    if t >= 2:
        Hs.append(h)
H = np.concatenate(Hs)
rows = np.vstack([U[p] - U[9] for p in range(9)] + [W[n] for n in (4, 7, 1, 6, 8, 5, 9)])
Y = H @ rows.T                                        # the 16 readings on real states
Yn = Y / Y.std(0)
sv = np.linalg.svd(Yn - Yn.mean(0), compute_uv=False) / np.sqrt(len(Yn))
P("1. 16 readings (9 score differences, reading rows of neurons 4, 7, 1, 6, 8, 5, 9), each scaled to unit sd on real states.")
P("   singular values: " + " ".join(f"{v:.3f}" for v in sv))
P(f"   determinant of the 16 x 16 matrix of rows is non-zero: rank {np.linalg.matrix_rank(rows)}, "
  f"condition number {np.linalg.cond(rows):.0f}")
P("")

# ---------- 2
x = np.array([0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4])
P("2. worked sequence x = " + " ".join(f"{v:5.1f}" for v in x))
P("   state before step t.  M, S = top two so far.  Then the levels, then the claimed value of every old input")
P("   (in the column of the step at which that input arrived; '--' = the next input never outscores it below L4).")
P("    t  x_t |    M     S |    L4    L7    L1    L6    L8    L9 |    L5  xstar | claimed value of x_0 ... x_(t-1)")
hh = np.zeros((1, 16))
for t in range(10):
    if t >= 1:
        lv = levels(hh, n_old=t)
        srt = np.sort(x[:t])[::-1]
        M = srt[0]; S = srt[1] if t >= 2 else np.nan
        cl = lv["C"][0][::-1]                          # index s = input s
        P(f"   {t:2d} {x[t]:5.1f} | {M:5.2f} {S:5.2f} | " + " ".join(f"{lv[k][0]:5.2f}" for k in ("L4", "L7", "L1", "L6", "L8", "L9"))
          + f" | {lv['L5'][0]:5.2f} {lv['xstar'][0]:6.2f} | " + " ".join(("   --" if np.isnan(v) else f"{v:5.2f}") for v in cl))
    hh = step(hh, x[[t]])
P("   true values:                                                                    " + " ".join(f"{v:5.2f}" for v in x[:9]))
P("")

# ---------- 3 and 4
def run_pop(dist, seed, n=40_000):
    Xp = sample(n, seed=seed, dist=dist)
    hp = np.zeros((n, 16))
    rec = []
    prev = None
    for t in range(9):
        if t >= 3:
            hist = Xp[:, :t]
            srt = np.sort(hist, 1)[:, ::-1]
            lv = levels(hp, n_old=t)
            cur = dict(M=srt[:, 0], S=srt[:, 1], xt=Xp[:, t], L5=lv["L5"], L4=lv["L4"], xs=lv["xstar"], C=lv["C"], t=t)
            if prev is not None:
                # prev: state before step t-1; its new input x_(t-1) now has age 1 (column 0 of cur C)
                rec.append(dict(M=prev["M"], S=prev["S"], x=prev["xt"], L5=prev["L5"], L4=prev["L4"],
                                c1=cur["C"][:, 0], xs=prev["xs"],
                                # one more step: needs the state before step t+1; filled below
                                xt_next=cur["xt"], L5_next=cur["L5"], S_next=cur["S"], idx=len(rec)))
            prev = cur
        hp = step(hp, Xp[:, t])
    return rec, Xp


for dist, seed in (("normal", 1236), ("uniform", 1237)):
    rec, Xp = run_pop(dist, seed)
    R = {k: np.concatenate([r[k] for r in rec]) for k in ("M", "S", "x", "L5", "L4", "c1", "xs")}
    ok = (R["S"] > 0.2 * R["M"])
    P(f"4. {dist} inputs, steps 3..7, states with S > 0.2 M ({ok.sum()} steps)")
    P(f"   (xstar - S)/M: {q(((R['xs'] - R['S']) / R['M'])[ok])}  sd {np.nanstd(((R['xs'] - R['S']) / R['M'])[ok]):.3f};"
      f"  L5/S: {q((R['L5'] / R['S'])[ok])}")
    below = ok & (R["x"] < R["S"])
    tgt = np.maximum(R["x"], R["L5"])
    d = ((R["c1"] - tgt) / R["M"])[below]
    P(f"   new input below S: (claimed value one step later - max(x_t, L5)) / M: {q(d)}  sd {np.nanstd(d):.3f}")
    for nm, m in (("x_t < L5", below & (R["x"] < R["L5"])), ("L5 < x_t < S", below & (R["x"] > R["L5"]))):
        dd = ((R["c1"] - tgt) / R["M"])[m]
        P(f"      {nm:14s}: {q(dd)}  sd {np.nanstd(dd):.3f}  n {np.isfinite(dd).sum()}")
    mid = ok & (R["x"] > R["S"]) & (R["x"] < R["L4"])
    dd = ((R["c1"] - R["x"]) / R["M"])[mid]
    P(f"      S < x_t < L4  : claimed - x_t: {q(dd)}  sd {np.nanstd(dd):.3f}  n {np.isfinite(dd).sum()}")
    P("")

# ---------- 3: hand-over age 1 -> age 2
n = 40_000
Xp = sample(n, seed=1238)
hp = np.zeros((n, 16)); hist_lv = {}
for t in range(9):
    if t >= 3:
        hist_lv[t] = levels(hp, n_old=t)
    hp = step(hp, Xp[:, t])
P("3. hand-over from neuron 5 to the satellites: the input x_(t-1), one step old before step t, two steps old after.")
P("   change of its claimed value over step t when x_t is low (below L5 and below S); units of M")
dl, cat = [], []
for t in range(4, 8):
    a, b = hist_lv[t], hist_lv[t + 1]
    histo = Xp[:, :t]
    srt = np.sort(histo, 1)[:, ::-1]
    M, S = srt[:, 0], srt[:, 1]
    low = (Xp[:, t] < a["L5"]) & (Xp[:, t] < S) & (S > 0.2 * M)
    xprev = Xp[:, t - 1]
    L5prev = hist_lv[t - 1]["L5"]
    d = (b["C"][:, 1] - a["C"][:, 0]) / M
    kind = np.where(xprev >= M, 3, np.where(xprev >= S, 2, np.where(xprev > L5prev, 1, 0)))
    dl.append(d[low]); cat.append(kind[low])
dl, cat = np.concatenate(dl), np.concatenate(cat)
for k, nm in enumerate(["it was below its L5 (unmarked)", "it was a contender (above L5, below S)",
                        "it is the runner-up", "it is the maximum"]):
    P(f"   {nm:40s}: {q(dl[cat == k])}  n {(cat == k).sum()}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_09_checks.txt").write_text(txt + "\n", encoding="utf-8")
