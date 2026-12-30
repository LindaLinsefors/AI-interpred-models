"""Juniper, 2026-12-30.  Which belt neuron's switch does the best linear rule over the units lack, at which age?

juniper_42 part A: the best linear rule over the units misses the next remembered values by 0.03-0.06 M at some ages, and
adding how far all nine neurons (0, 3, 10-15, 2) are below zero repairs it.  Here the nine are added ONE AT A TIME.
Correction of a label: the ages printed by juniper_41 and juniper_42 as 'age at step 8' are the ages at step 9 (one more).
The remembered value at state 9 of an input a steps old is read at age a + 1 (after one more input of 0), so the cells are,
by reading age: 2 (neuron 0 alone, a ceiling), 3 (neuron 3 with a positive weight, a floor, plus 12, 13, 14), 4, 5 (neuron 11,
ceiling), 6 (neuron 10, ceiling), 7 and 8 (neuron 15 positive: floor; neurons 0 and 10 negative), 9 (neuron 14).
Guesses written before running (17:19): the rule is already good at the three ceiling cells (reading ages 2, 5, 6: that is
what juniper_42 shows, 0.015, 0.021, 0.014).  At reading age 3 neuron 3 alone repairs most of it (0.032 -> under 0.018);
at reading ages 7 and 8 neuron 15 alone repairs most (0.052, 0.062 -> under 0.03); at 9 neuron 14 (0.036 -> under 0.02).
Output: juniper_55_which_switch.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, W, w

NEUR = [0, 3, 10, 11, 12, 13, 14, 15, 2]


def load(tag, t=8):
    d = np.load(HERE / f"juniper_30_units_data{tag}.npz")
    X, V, F, TOP, TH, H = (d[k] for k in ("X", "V", "F", "TOP", "TH", "H"))
    M = X[:, :t + 1].max(1)
    S = np.sort(X[:, :t + 1], 1)[:, -2]
    x = X[:, t + 1]
    kick = np.column_stack([np.maximum(x[:, None] - TH[:, t], 0), np.maximum(x - TOP[:, t], 0)])
    feats = np.column_stack([V[:, t, t::-1], TH[:, t], TOP[:, t], F[:, t], x, kick, np.maximum(x - F[:, t], 0), np.minimum(x, 0)]) / M[:, None]
    targ = V[:, t + 1, t + 1::-1] / M[:, None]                 # column a = the input that is a steps old at step t+1
    pre = H[:, t] @ W.T + x[:, None] * w
    pre2 = np.maximum(pre, 0) @ W.T
    c1 = np.maximum(-pre[:, NEUR], 0) / M[:, None]             # clipped amounts at step t+1
    c2 = np.maximum(-pre2[:, NEUR], 0) / M[:, None]            # and at the step after, for an input of 0
    ok = (S > 0.2 * M) & np.isfinite(feats).all(1) & np.isfinite(targ[:, 1:t + 1]).all(1)
    return feats[ok], targ[ok], c1[ok], c2[ok]


fa, ya, c1a, c2a = load("")
fb, yb, c1b, c2b = load("_seed1301")
out = [f"fit on {len(fa)} states (seed 1300), tested on {len(fb)} (seed 1301); step 8 to 9, S > 0.2 M; rms error of the remembered value at state 9, in M",
       "   read at age |  units only | plus the clipped amounts (this step and the next) of neuron: " + " ".join(f"{m:6d}" for m in NEUR) + " |  all nine"]
for a in range(1, 9):
    def err(xa, xb):
        co = np.linalg.lstsq(xa, ya[:, a], rcond=None)[0]
        return np.sqrt(np.mean((yb[:, a] - xb @ co) ** 2))
    one = [err(np.column_stack([fa, c1a[:, i], c2a[:, i]]), np.column_stack([fb, c1b[:, i], c2b[:, i]])) for i in range(len(NEUR))]
    out.append(f"   {a + 1:11d} |  {err(fa, fb):.3f}      |                                                            " + " ".join(f"{v:6.3f}" for v in one)
               + f" |  {err(np.column_stack([fa, c1a, c2a]), np.column_stack([fb, c1b, c2b])):.3f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_55_which_switch.txt").write_text(txt + "\n", encoding="utf-8")
