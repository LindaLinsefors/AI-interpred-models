"""Juniper, 2026-12-30.  The handicap of a NEW maximum (open point 2 of compare_1230.md).

Measured (juniper_32): a new maximum is remembered 0.20 x below the new runner-up at the step it arrives and 0.10 x below
it one step later (x = its value), with a wide spread.  Where do the two numbers come from?
A. At arrival.  Guess: the entry rule plus the newcomer's own marks, with the age-0 column of the mark table from the
   weights:  v_new = x + sum_n K_n(0) (x - theta_n)+,  nothing fitted.  Comparator 7 and neuron 4 take 0.93 and 0.47 off
   per unit above (nearly) the top.  Tested against the measured remembered value; guess: under a third of its variance left
   (against 'the released old maximum minus 0.2 x').
B. One step later (next input below the floor).  Fit the newcomer's remembered value on x, its five kicks and its height
   above the floor (7 numbers) to see how much a linear rule in these explains, and read the coefficients.
C. The dent itself one step later = released old maximum - newcomer: left by 'a constant 0.10 x', by A carried one step
   with the mean rise, and by B.
Output: juniper_45_newmax_dent.txt
"""
import sys

import numpy as np

from juniper_levels import HERE

d = np.load(HERE / "juniper_30_units_data.npz")
X, V, F, TOP, TH = (d[k] for k in ("X", "V", "F", "TOP", "TH"))
KA = np.load(HERE / "juniper_32_tables.npz")["KA"]
n = len(X); idx = np.arange(n)
rows = []
for t in range(3, 9):
    order = np.argsort(-X[:, :t], 1)
    pM, pS = order[:, 0], order[:, 1]
    M, S = X[idx, pM], X[idx, pS]
    x = X[:, t]
    kick = np.column_stack([np.maximum(x[:, None] - TH[:, t - 1], 0), np.maximum(x - TOP[:, t - 1], 0)])
    ev = (S > 0.2 * M) & (x > M) & (t - pM <= 7) & (X[:, t + 1] < F[:, t])
    g = ev & np.isfinite(V[:, t, t]) & np.isfinite(V[:, t + 1, t]) & np.isfinite(V[idx, t + 1, pM]) & np.isfinite(V[idx, t, pM])
    rows.append(np.column_stack([x, V[:, t, t], V[:, t + 1, t], V[idx, t, pM], V[idx, t + 1, pM], kick, np.maximum(x - F[:, t - 1], 0), M, TOP[:, t - 1], t - pM])[g])
r = np.vstack(rows)
x, v0, v1, o0, o1 = r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4]
kick, hf, M, top, e = r[:, 5:10], r[:, 10], r[:, 11], r[:, 12], r[:, 13]
out = [f"{len(r)} new maxima (above the old maximum, S > 0.2 M, next input below the floor).  Everything divided by the new maximum x."]
rel = lambda a, b: np.mean(((a - b) / x) ** 2)
pred0 = x + kick @ KA[:, 0]
base0 = o0 - np.mean((o0 - v0) / x) * x
out.append(f"A. at arrival: remembered value of the newcomer.  mean (old maximum released - newcomer) {np.mean((o0 - v0) / x):.3f}; rms error of 'old maximum - that mean': {np.sqrt(rel(v0, base0)):.3f};"
           f" of x + sum K_n(0) k_n (nothing fitted): {np.sqrt(rel(v0, pred0)):.3f}, mean error {np.mean((pred0 - v0) / x):+.3f}; variance left {rel(v0, pred0) / rel(v0, base0):.3f}")
out.append("   age-0 column of K (comparators 7, 1, 6, 8, neuron 4): " + " ".join(f"{v:+.2f}" for v in KA[:, 0]))
Xd = np.column_stack([x, kick, hf]) / x[:, None]
b0 = np.linalg.lstsq(Xd, v0 / x, rcond=None)[0]
out.append(f"   fitted instead (x, five kicks, height above the floor): " + " ".join(f"{v:+.2f}" for v in b0) + f"; variance left {np.mean((v0 / x - Xd @ b0) ** 2) / rel(v0, base0):.3f}")
b1 = np.linalg.lstsq(Xd, v1 / x, rcond=None)[0]
base1 = o1 - np.mean((o1 - v1) / x) * x
out.append(f"B. one step later: mean (old maximum - newcomer) {np.mean((o1 - v1) / x):.3f}, sd {np.std((o1 - v1) / x):.3f}; rms error of 'old maximum - that mean' {np.sqrt(rel(v1, base1)):.3f}")
out.append(f"   fitted (x, kicks 7, 1, 6, 8, 4, height above the floor): " + " ".join(f"{v:+.2f}" for v in b1) + f"; rms error {np.sqrt(np.mean((v1 / x - Xd @ b1) ** 2)):.3f}; variance left {np.mean((v1 / x - Xd @ b1) ** 2) / rel(v1, base1):.3f}")
rise = np.mean((v1 - v0) / x)
out.append(f"   the newcomer rises by {rise:+.3f} x from the step it arrives to the next (sd {np.std((v1 - v0) / x):.3f}); A carried one step with that mean rise: rms error {np.sqrt(rel(v1, pred0 + rise * x)):.3f}")
dent = (o1 - v1) / x
for name, pr in (("a constant", np.full(len(r), dent.mean())), ("A carried one step", (o1 - pred0 - rise * x) / x), ("B", (o1 / x - Xd @ b1))):
    out.append(f"C. dent one step later, left by {name}: {np.mean((dent - pr) ** 2) / np.var(dent):.3f}")
out.append("   mean dent one step later by age e of the old maximum, measured | from B: " + "  ".join(f"{int(k)}: {dent[e == k].mean():.3f} | {(o1 / x - Xd @ b1)[e == k].mean():.3f}" for k in range(1, 8)))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_45_newmax_dent.txt").write_text(txt + "\n", encoding="utf-8")
