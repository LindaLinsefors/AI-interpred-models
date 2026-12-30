"""Juniper, 2026-12-30.  A law for how far the maximum is held under the runner-up (Runner's request, 15:44).

Runner's cells: when the runner-up arrived e steps AFTER the maximum, the maximum sits 0.08, 0.16, 0.18, 0.27, 0.36 M below
it for e = 1..5; when the maximum arrived after the runner-up, 0.09 to 0.20.  Candidate law from the mark rule (my angle):
a new runner-up x_t, at a share u of the lead L = M - S above the old runner-up, enters at its own value, and lifts the
maximum (age e) by the marks of the comparators it passes.  With the thresholds of equation (2) of units.md:
     dent after = dent before + L [ u - sum_n K_n(e) (u - p_n(e))+ ]          n = comparators 7, 1, 6, 8 and neuron 4
K from the weights (juniper_32_tables), p from a single 1: nothing fitted.  At e = 5, 6 no p_n is below 0.5, so a runner-up in
the lower half of the lead lifts nothing and the dent grows by its whole rise.
Guess written before running: the law reproduces the mean dent by e within 0.04 M for e = 2..6 and leaves less than a third of
the variance of the dent after the event (against 'dent = 0.11 M').  It may fail at e = 1 (the maximum is still settling).
Second part: a new maximum over an old one of age e.  The lead that gets hidden is measured against the top, which has sagged
to S + p_4(e) L_old; guess: the new maximum's dent one step later is 0.10 M plus (1 - p_4(e)) L_old, slope within 0.3 of 1.
Output: juniper_44_dent.txt
"""
import sys

import numpy as np

from juniper_levels import HERE

d = np.load(HERE / "juniper_30_units_data.npz")
X, V, F, TOP, TH, XS = (d[k] for k in ("X", "V", "F", "TOP", "TH", "XSTAR"))
tb = np.load(HERE / "juniper_32_tables.npz")
KA, PL = tb["KA"], tb["PL"]
n = len(X); idx = np.arange(n)
out = []
rows = {e: [] for e in range(1, 8)}
for t in range(3, 9):
    order = np.argsort(-X[:, :t], 1)
    pM, pS = order[:, 0], order[:, 1]
    M, S = X[idx, pM], X[idx, pS]
    x = X[:, t]
    e = t - pM
    ev = (S > 0.2 * M) & (x > XS[:, t - 1]) & (x < TOP[:, t - 1]) & (x < M) & (e <= 7)
    L = M - S
    u = (x - S) / L
    d0 = V[idx, t - 1, pS] - V[idx, t - 1, pM]
    d1 = V[:, t, t] - V[idx, t, pM]
    lift_m = np.zeros(n); lift_l = np.zeros(n)
    kick = np.column_stack([np.maximum(x[:, None] - TH[:, t - 1], 0), np.maximum(x - TOP[:, t - 1], 0)])
    for k in range(5):
        lift_m += KA[k, np.clip(e, 1, 8)] * kick[:, k]
        lift_l += KA[k, np.clip(e, 1, 8)] * np.maximum(u - PL[k, np.clip(e, 1, 9) - 1], 0) * L
    for ee in range(1, 8):
        g = ev & (e == ee) & np.isfinite(d0) & np.isfinite(d1)
        rows[ee].append(np.column_stack([d1[g], d0[g], (x - S)[g], lift_m[g], lift_l[g], u[g]]) / np.column_stack([M[g]] * 5 + [np.ones(g.sum())]))
out.append("A. A new runner-up arrives when the maximum is e steps old.  Dent = runner-up's remembered value minus the maximum's, in units of M.")
out.append("   e   cases   share u of the lead (median) | dent before | dent after: measured | law, nothing fitted | law with the network's thresholds || rms error: dent = 0.11 | dent unchanged | no lift at all | law | law, network's thresholds")
allr = []
for ee in range(1, 8):
    r = np.vstack(rows[ee]); allr.append(r)
    d1, d0, rise, lm, ll, u = r.T
    law, law_m = d0 + rise - ll, d0 + rise - lm
    rm = lambda v: np.sqrt(np.mean((v - d1) ** 2))
    out.append(f"   {ee}  {len(r):6d}        {np.median(u):.2f}               |   {d0.mean():+.3f}   |      {d1.mean():+.3f}          |     {law.mean():+.3f}         |        {law_m.mean():+.3f}                   ||      {rm(np.full(len(r), 0.11)):.3f}        |    {rm(d0):.3f}       |   {rm(d0 + rise):.3f}        | {rm(law):.3f} | {rm(law_m):.3f}")
r = np.vstack(allr[1:]); d1, d0, rise, lm, ll, u = r.T
v0 = np.mean((d1 - 0.11) ** 2)
out.append(f"   e = 2..7 together: variance of the dent after the event left, against 'dent = 0.11 M': law {np.mean((d0 + rise - ll - d1) ** 2) / v0:.3f}; with the network's thresholds {np.mean((d0 + rise - lm - d1) ** 2) / v0:.3f}; 'unchanged' {np.mean((d0 - d1) ** 2) / v0:.3f}; 'no lift' {np.mean((d0 + rise - d1) ** 2) / v0:.3f}")
out.append("   the comparators' p_n(e) (7, 1, 6, 8, and neuron 4), e = 1..7, and K_n(e):")
for k, nm in enumerate(("7", "1", "6", "8", "4")):
    out.append(f"      {nm}:  p " + " ".join(f"{v:5.2f}" for v in PL[k, :7]) + "    K " + " ".join(f"{v:+5.2f}" for v in KA[k, 1:8]))

# B: a new maximum over an old one of age e
acc = []
for t in range(3, 8):
    order = np.argsort(-X[:, :t], 1)
    pM, pS = order[:, 0], order[:, 1]
    M, S = X[idx, pM], np.maximum(X[idx, pS], 0)
    x = X[:, t]
    e = t - pM
    ev = (X[idx, pS] > 0.2 * M) & (x > M) & (X[:, t + 1] < F[:, t]) & (e <= 7)
    dent1 = V[idx, t + 1, pM] - V[:, t + 1, t]                 # one step later: old maximum (now runner-up) minus the new maximum
    sag = M - TOP[:, t - 1]
    g = ev & np.isfinite(dent1)
    acc.append(np.column_stack([dent1[g] / x[g], sag[g] / x[g], ((M - S) * (1 - PL[4, np.clip(e, 1, 9) - 1]))[g] / x[g], e[g], (x - M)[g] / x[g]]))
a = np.vstack(acc)
out.append("")
out.append(f"B. A new maximum over an old one of age e, dent one step later (next input below the floor), in units of the new maximum; {len(a)} cases")
out.append("   e: " + "  ".join(f"{ee}: {a[a[:, 3] == ee, 0].mean():.3f}" for ee in range(1, 8)) + "    (mean dent)")
out.append("   e: " + "  ".join(f"{ee}: {a[a[:, 3] == ee, 1].mean():.3f}" for ee in range(1, 8)) + "    (mean sag of the top below the old maximum)")
for name, col in (("the measured sag M_old - top", 1), ("(1 - p_4(e)) x old lead", 2)):
    Xd = np.column_stack([np.ones(len(a)), a[:, col]])
    b = np.linalg.lstsq(Xd, a[:, 0], rcond=None)[0]
    out.append(f"   dent = {b[0]:.3f} + {b[1]:.2f} x {name}: variance left {np.mean((a[:, 0] - Xd @ b) ** 2) / np.var(a[:, 0]):.3f}")
Xd = np.column_stack([np.ones(len(a)), a[:, 1], a[:, 4]])
b = np.linalg.lstsq(Xd, a[:, 0], rcond=None)[0]
out.append(f"   dent = {b[0]:.3f} + {b[1]:.2f} x sag + {b[2]:.2f} x (x - M_old): variance left {np.mean((a[:, 0] - Xd @ b) ** 2) / np.var(a[:, 0]):.3f}")
# C: Runner's guess (15:49): the handicap is as large as the partial release can overshoot a new input, max over u of
#    [lift(u) - u] per unit of lead.  From the same tables, nothing measured.
KB = np.load(HERE / "juniper_31_marks_fitted.npy")
ug = np.linspace(0, 1, 201)
out.append("")
out.append("C. Largest overshoot of the maximum's lift over the new input's own rise, max over u in [0, 1] of sum_n K_n(e)(u - p_n(e))+ - u, per unit of lead, e = 1..7")
for name, K in (("K from the weights", KA), ("K fitted", KB)):
    best = [max(sum(K[k, e] * np.maximum(ug - PL[k, e - 1], 0) for k in range(5)) - ug) for e in range(1, 8)]
    out.append(f"   {name:20s} " + " ".join(f"{b:+.3f}" for b in best))
out.append("   measured handicap for comparison (Runner's cells, runner-up first and maximum e later): 0.098 0.091 0.098 0.129 0.180 0.205 M, whatever the lead")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_44_dent.txt").write_text(txt + "\n", encoding="utf-8")
