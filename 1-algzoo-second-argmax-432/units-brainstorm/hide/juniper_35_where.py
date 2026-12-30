"""Juniper, 2026-12-30 (angle 'run the explanation').  Where do the program and the network part ways?

Runs the program of juniper_34 (imported) and compares its units with the network's at every step:
1. rms difference between the program's remembered values and the network's (units of M), by step and by which input
   (maximum, runner-up, others), for 'page' and 'marks from the weights'; and the same for the floor and the top.
2. For 'page': which input the program names when it is wrong and the network is right, and what the last input was.
Guess written before running: the marks program's error for the maximum grows step by step (it adds up marks, nothing
pulls it back), reaching more than 0.2 M at the end; the page program's stays flat below 0.15 M.
Output: juniper_35_where.txt
"""
import sys

import numpy as np

import juniper_34_program as pg
from juniper_levels import HERE

X, V, F, TOP, ANS, n, idx = pg.X, pg.R, pg.F, pg.TOP, pg.ANS, pg.n, pg.idx
out = []
P = out.append


def run_trace(version, K=None):
    """Same program as pg.run, keeping rho, floor and top after every step."""
    rho = np.full((n, 10), np.nan); Fp = np.zeros(n); Mp = np.zeros(n); pM = np.full(n, -1)
    RH = np.full((n, 10, 10), np.nan); FL = np.zeros((n, 10)); TP = np.zeros((n, 10)); ans = np.zeros((n, 10), int)
    kind = np.zeros((n, 10), int)
    for t in range(10):
        x = X[:, t]
        S = pg.top_of(rho, t)
        a = np.clip(np.where(pM >= 0, t - pM, 1), 1, 9)
        lead = np.maximum(Mp - S, 0)
        th = S[:, None] + pg.PL[:4, a - 1].T * lead[:, None]; top = S + pg.PL[4, a - 1] * lead
        ans[:, t] = pg.readout(t, rho, th, top, x)
        k = np.column_stack([np.maximum(x[:, None] - th, 0), np.maximum(x - top, 0)])
        newmax = k[:, 4] > 0
        kind[:, t] = np.select([x < Fp, x < S, ~newmax], [0, 1, 2], 3)
        had = pM >= 0
        if version == "page":
            rel = newmax & had
            rho[rel, pM[rel]] = Mp[rel]
        else:
            for i in range(t):
                if t - i <= 8:
                    rho[:, i] += k @ K[:, t - i]
        st = had & (pM == t - 1) & ~newmax
        rho[st, pM[st]] += 0.115 * Mp[st]
        Sold = pg.top_of(rho, t)
        ent = np.maximum(x, Fp) - np.where(x < Fp, 0.038, np.where(x < S, 0.019, 0.0)) * Mp
        rho[:, t] = np.where(newmax, Sold - 0.215 * x, ent)
        if version == "page":
            up = had & ~newmax & (x >= S)
            rho[up, pM[up]] = x[up] - 0.11 * Mp[up]
        Fp = np.where(newmax, np.maximum(0.876 * top - 0.088 * x, 0),
                      np.where(x >= S, Fp + 0.6 * (x - Fp), np.where(x > Fp, Fp + 0.4 * (x - Fp), Fp)))
        pM = np.where(newmax, t, pM); Mp = np.where(newmax, x, Mp)
        RH[:, t] = rho; FL[:, t] = Fp
        S2 = pg.top_of(rho, t + 1) if t < 9 else S
        a2 = np.clip(t + 1 - pM, 1, 9)
        TP[:, t] = S2 + pg.PL[4, a2 - 1] * np.maximum(Mp - S2, 0)
    return RH, FL, TP, ans, kind


for name, ver, K in (("page", "page", None), ("marks from the weights", "marks", pg.KA), ("marks fitted", "marks", pg.KB)):
    RH, FL, TP, ans, kind = run_trace(ver, K)
    P(f"{name}: rms of (program - network) in units of M, states with S > 0.2 M")
    P("   after step   maximum  runner-up  third   others |  floor    top  | share of states where the program's largest remembered value is the network's")
    for t in range(2, 9):
        order = np.argsort(-X[:, :t + 1], 1)
        M_, S_ = X[idx, order[:, 0]], X[idx, order[:, 1]]
        ok = S_ > 0.2 * M_
        e = (RH[:, t, :t + 1] - V[:, t, :t + 1]) / M_[:, None]
        cols = []
        for sel in (order[:, 0], order[:, 1], order[:, 2]):
            cols.append(np.sqrt(np.nanmean(e[idx, sel][ok] ** 2)))
        mask = np.ones((n, t + 1), bool); mask[idx[:, None], order[:, :3]] = False
        cols.append(np.sqrt(np.nanmean(e[ok][mask[ok]] ** 2)))
        ef = np.sqrt(np.nanmean(((FL[:, t] - F[:, t]) / M_)[ok] ** 2)); et = np.sqrt(np.nanmean(((TP[:, t] - TOP[:, t]) / M_)[ok] ** 2))
        same = np.nanargmax(np.where(np.isfinite(RH[:, t, :t + 1]), RH[:, t, :t + 1], -9), 1) == np.nanargmax(np.where(np.isfinite(V[:, t, :t + 1]), V[:, t, :t + 1], -9), 1)
        P(f"   {t:10d}   " + "   ".join(f"{c:6.3f}" for c in cols) + f" | {ef:6.3f} {et:6.3f} | {same[ok].mean():.3f}")
    if ver == "page":
        tr = np.argsort(X, 1)[:, -2]
        order = np.argsort(-X, 1)
        posS = np.sort(X, 1)[:, -2] > 0
        bad = posS & (ans[:, 9] != tr) & (ANS[:, 9] == tr)
        who = np.select([ans[:, 9] == order[:, 0], ans[:, 9] == order[:, 2], ans[:, 9] == 9], ["the maximum", "the third", "the last input"], "another")
        P(f"   page program wrong, network right: {bad.sum()} sequences.  The program names: " + ", ".join(f"{w} {np.mean(who[bad] == w):.2f}" for w in ("the maximum", "the third", "the last input", "another")))
        kn = ["below the floor", "floor to runner-up", "runner-up to top", "above the top"]
        P("   by what the program took the last input for: " + ", ".join(f"{kn[k]} {np.mean(kind[bad, 9] == k):.2f} (of all sequences {np.mean(kind[posS, 9] == k):.2f})" for k in range(4)))
        fake = (kind[:, 1:] == 3) & (X[:, 1:] < np.maximum.accumulate(X, 1)[:, :-1])
        P(f"   share of these with an input the program took for a new maximum though it was below the maximum: {fake[bad].any(1).mean():.2f} (of all sequences {fake[posS].any(1).mean():.2f})")
    P("")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_35_where.txt").write_text(txt + "\n", encoding="utf-8")
