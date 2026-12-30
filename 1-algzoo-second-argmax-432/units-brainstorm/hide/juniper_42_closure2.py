"""Juniper, 2026-12-30 (angle 'run the explanation').  What do the units lack?  Two follow-ups to juniper_41.

A. juniper_41: the best linear rule over our units predicts the next remembered value to 0.010-0.015 M at ages 1, 3, 4, 5
   but only to 0.03-0.06 M at ages 2, 6, 7, 8.  Guess: what is missing there are the switches of the belt's own neurons
   (0, 3, 10-15) and of neuron 2, which the units do not hold.  Test: add to the 22 numbers how far each of these nine
   neurons is below zero (its clipped amount) at step 9 and at the next, hypothetical step with input 0.  These come from
   the network's state, so this is a diagnosis, not a program.
B. The same best linear rule one step earlier (units after step 7 -> remembered values after step 8, entry of x_8 included),
   then the read-out at step 9 with the network's thresholds: how many answers does the best linear rule over these units get?
   Compare: the network's own units 99.2%, our mixed rules 94.1%.
Guesses written before running: A brings ages 2, 6, 7, 8 to 0.02 M or better; B gives 96 to 97.5%.
Output: juniper_42_closure2.txt
"""
import sys

import numpy as np

import juniper_34_program as pg
from juniper_levels import HERE, W, step, w

BELT2 = [0, 3, 10, 11, 12, 13, 14, 15, 2]
out = []


def load(tag, t):
    """Features after step t and targets after step t+1 (all old inputs by age, and the newest)."""
    d = np.load(HERE / f"juniper_30_units_data{tag}.npz")
    X, V, F, TOP, TH, H = (d[k] for k in ("X", "V", "F", "TOP", "TH", "H"))
    n = len(X)
    M = X[:, :t + 1].max(1)
    S = np.sort(X[:, :t + 1], 1)[:, -2]
    x = X[:, t + 1]
    kick = np.column_stack([np.maximum(x[:, None] - TH[:, t], 0), np.maximum(x - TOP[:, t], 0)])
    feats = np.column_stack([V[:, t, t::-1], TH[:, t], TOP[:, t], F[:, t], x, kick, np.maximum(x - F[:, t], 0), np.minimum(x, 0)]) / M[:, None]
    targ = V[:, t + 1, t + 1::-1] / M[:, None]                 # columns: the newest (x_(t+1)), then ages 1, 2, .. at step t
    pre = H[:, t] @ W.T + x[:, None] * w                       # pre-activations at step t+1
    pre2 = np.maximum(pre, 0) @ W.T                            # and at the step after, for an input of 0
    clips = np.column_stack([np.maximum(-pre[:, BELT2], 0), np.maximum(-pre2[:, BELT2], 0)]) / M[:, None]
    ok = (S > 0.2 * M) & np.isfinite(feats).all(1) & np.isfinite(targ[:, :t + 2 if t < 8 else t + 1]).all(1)
    return dict(f=feats, y=targ, c=clips, ok=ok, M=M, d=d)


# ---- A
a_, b_ = load("", 8), load("_seed1301", 8)
out.append("A. step 8 -> 9, rms error in units of M on the fresh sample: best linear rule over the units | the same with the clipped amounts of neurons 0, 3, 10-15, 2 added")
for a in range(1, 9):
    col = a                                                    # targ column a = the input that is a steps old at step 8
    res = []
    for extra in (False, True):
        fa = np.column_stack([a_["f"], a_["c"]]) if extra else a_["f"]
        fb = np.column_stack([b_["f"], b_["c"]]) if extra else b_["f"]
        ga, gb = a_["ok"], b_["ok"]
        coef = np.linalg.lstsq(fa[ga], a_["y"][ga, col], rcond=None)[0]
        res.append(np.sqrt(np.mean((b_["y"][gb, col] - fb[gb] @ coef) ** 2)))
    out.append(f"   age {a} at step 8:   {res[0]:.3f} | {res[1]:.3f}")

# ---- B
a_, b_ = load("", 7), load("_seed1301", 7)
Vhat = np.full((len(b_["M"]), 10), np.nan)
ga = a_["ok"]
for col in range(9):                                           # col 0 = x_8 itself (position 8), col k = position 8 - k
    coef = np.linalg.lstsq(a_["f"][ga], a_["y"][ga, col], rcond=None)[0]
    Vhat[:, 8 - col] = (b_["f"] @ coef) * b_["M"]
d = b_["d"]
X, TH, TOP, ANS, V = d["X"], d["TH"], d["TOP"], d["ANS"], d["V"]
pg.n = len(X)
tr = np.argsort(X, 1)[:, -2]
ok = (np.sort(X, 1)[:, -2] > 0) & np.isfinite(Vhat[:, :9]).all(1)
net = ANS[:, 9]
nw = ok & (net != tr)
for name, rho in (("the network's own remembered values after step 8", V[:, 8]), ("predicted from the units after step 7 by the best linear rule", Vhat)):
    pr = pg.readout(9, rho, TH[:, 8], TOP[:, 8], X[:, 9])
    pw = ok & (pr != tr)
    out.append(f"B. read-out at step 9 from {name}: same answer {np.mean(pr[ok] == net[ok]):.3f}; of the network's mistakes the same wrong input {np.mean(pr[nw] == net[nw]):.3f}; of its own mistakes also the network's {np.mean(pr[pw] == net[pw]):.3f}")
e = (Vhat[:, :9] - V[:, 8, :9]) / X[:, :8].max(1)[:, None]
out.append("   rms error of the predicted remembered values after step 8 (units of M), by position 0..8: " + " ".join(f"{np.sqrt(np.nanmean(e[ok, i] ** 2)):.3f}" for i in range(9)))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_42_closure2.txt").write_text(txt + "\n", encoding="utf-8")
