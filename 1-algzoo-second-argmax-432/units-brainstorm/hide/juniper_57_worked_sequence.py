"""Juniper, 2026-12-30.  The sequence of the figure in what_it_remembers.md, step by step, in ceilings and deficits.

Sequence: 0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, then two inputs of my own choosing (0.2 and 1.0) to fill ten steps.
After every step: neuron 4's level (top), the floor, the four comparator thresholds (all for the NEXT input, by bisection or
directly from the weights), and for every old place the ceiling (comparators' part), the deficit (minus the rest) and the
remembered value, each read after one more input of 0 as in the page; which of the belt neurons 0, 3, 10-15 are off at that
reading; and which input the network names if the sequence ends here.
Purpose: a worked example for questions, and a check of the figure's numbers with my own code (the figure's ceilings after
x_5 = 0.9 are 1.59, 1.28, 0.98, 0.86, 0.86, 1.06 and its bars 0.67, 0.54, 0.61, 0.82, 0.58, 0.92).
Output: juniper_57_worked_sequence.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, levels, step, w

COMP = [7, 1, 6, 8]
BELT = [0, 3, 10, 11, 12, 13, 14, 15]
xs = [0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, 0.2, 1.0]
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
out = []
h = np.zeros((1, 16))
for t, x in enumerate(xs):
    h = step(h, np.array([x]))
    sc = (h @ U.T)[0]
    named = int(np.argmax(sc[9 - t:]))
    lv = levels(h, n_old=min(t + 1, 9), claimed=False)
    h1 = step(h, np.zeros(1))
    off = [m for m in BELT if h1[0, m] <= 0]
    out.append(f"after x_{t} = {x:+.1f}:  named now: x_{named};   for the next input: top {lv['L4'][0]:.2f}, floor {lv['L5'][0]:.2f}, thresholds of 7, 1, 6, 8: "
               + ", ".join(f"{(h @ W[m])[0] / abs(w[m]):.2f}" for m in COMP) + f";   belt neurons off after one more 0: {off if off else 'none'}")
    rows = {"input": [], "ceiling": [], "deficit": [], "remembered": []}
    for i in range(t + 1):
        a = t - i + 1
        if a > 9:
            continue
        dU = (U[9 - a] - U[9]) / beta[a]
        c = float(h1[0, [1, 6, 7, 8]] @ dU[[1, 6, 7, 8]])
        r = float(h1[0] @ dU)
        rows["input"].append(f"x_{i}={xs[i]:+.1f}"); rows["ceiling"].append(f"{c:7.2f}"); rows["deficit"].append(f"{c - r:7.2f}"); rows["remembered"].append(f"{r:7.2f}")
    out.append("      " + " ".join(f"{s:>9s}" for s in rows["input"]))
    for k in ("ceiling", "deficit", "remembered"):
        out.append(f"      " + " ".join(f"{s:>9s}" for s in rows[k]) + f"   {k}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_57_worked_sequence.txt").write_text(txt + "\n", encoding="utf-8")
