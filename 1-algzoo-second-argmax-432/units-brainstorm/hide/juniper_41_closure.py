"""Juniper, 2026-12-30 (angle 'run the explanation').  Could ANY linear rule over the same units run the network?

Our hand-written rules predict the remembered values one step ahead to 0.03-0.10 M.  Is that the rules' fault, or do the
units lack something?  Fit the best rule of the same kind: after step 9 (a hypothetical tenth input would be next), each
old input's remembered value as a linear function of the units after step 8,
   the nine remembered values (by age), the four comparator thresholds, the top, the floor, x_9,
   the five kicks of x_9, how far x_9 is above the floor, and the negative part of x_9
(22 numbers, everything divided by M, no constant).  One fit per age, on the first sample; errors on the fresh sample.
If the units after step 8 were the whole state and only the comparators and neuron 4 switched, this would be exact.
Guess written before running: rms error 0.01-0.02 M for inputs 2-6 steps old at step 8 (three to ten times better than our
rules), worse for the input that is one step old and for the oldest.
Output: juniper_41_closure.txt
"""
import sys

import numpy as np

from juniper_levels import HERE


def load(tag):
    d = np.load(HERE / f"juniper_30_units_data{tag}.npz")
    X, V, F, TOP, TH = (d[k] for k in ("X", "V", "F", "TOP", "TH"))
    n = len(X)
    M = X[:, :9].max(1)
    S = np.sort(X[:, :9], 1)[:, -2]
    x = X[:, 9]
    kick = np.column_stack([np.maximum(x[:, None] - TH[:, 8], 0), np.maximum(x - TOP[:, 8], 0)])
    feats = np.column_stack([V[:, 8, 8::-1], TH[:, 8], TOP[:, 8], F[:, 8], x, kick, np.maximum(x - F[:, 8], 0), np.minimum(x, 0)]) / M[:, None]
    targ = V[:, 9, 8:0:-1] / M[:, None]                          # columns: the input that is 1, 2, .. 8 steps old at step 8
    old = V[:, 8, 8:0:-1] / M[:, None]
    ok = (S > 0.2 * M) & np.isfinite(feats).all(1) & np.isfinite(targ).all(1)
    kd = np.select([x < F[:, 8], x < d["XSTAR"][:, 8], x < TOP[:, 8]], [0, 1, 2], 3)
    return feats[ok], targ[ok], old[ok], kd[ok], kick[ok] / M[ok, None]


fa, ta, oa, ka, kka = load("")
fb, tb, ob, kb, kkb = load("_seed1301")
KB = np.load(HERE / "juniper_31_marks_fitted.npy")
kinds = ["below the floor", "floor to runner-up", "runner-up to top", "above the top"]
out = [f"fit on {len(fa)} states (seed 1300), tested on {len(fb)} (seed 1301); step 8 to step 9, S > 0.2 M.  rms error of the remembered value after the step, in units of M",
       "   age at step 8 |  no change   our marks (fitted K)   best linear rule over the units, by kind of x_9: " + " | ".join(kinds) + " || all kinds: one fit | one fit per kind"]
for a in range(1, 9):
    y_a, y_b = ta[:, a - 1], tb[:, a - 1]
    b = np.linalg.lstsq(fa, y_a, rcond=None)[0]
    e_all = y_b - fb @ b
    marks = ob[:, a - 1] + kkb @ KB[:, a]
    per = []
    e_kind = np.zeros(len(y_b))
    for k in range(4):
        ga, gb = ka == k, kb == k
        bk = np.linalg.lstsq(fa[ga], y_a[ga], rcond=None)[0]
        e_kind[gb] = y_b[gb] - fb[gb] @ bk
        per.append(np.sqrt(np.mean(e_kind[gb] ** 2)))
    out.append(f"   {a:13d} |  {np.sqrt(np.mean((y_b - ob[:, a - 1]) ** 2)):.3f}        {np.sqrt(np.mean((y_b - marks) ** 2)):.3f}                 " + " | ".join(f"{v:15.3f}" for v in per)
               + f" || {np.sqrt(np.mean(e_all ** 2)):.3f} | {np.sqrt(np.mean(e_kind ** 2)):.3f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_41_closure.txt").write_text(txt + "\n", encoding="utf-8")
