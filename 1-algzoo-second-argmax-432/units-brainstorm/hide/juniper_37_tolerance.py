"""Juniper, 2026-12-30 (angle 'run the explanation').  How exact must the units be to give the network's answers?

Take the network's own units one step before the end (remembered values, thresholds, top), add noise of a given size to
the remembered values, or to the thresholds and the top, and read the answer with the read-out rule of juniper_32.
Tells what accuracy a rule for the units needs before a program can reproduce the network's mistakes.
Guess written before running: noise of 0.02 M on the remembered values already loses a third of the network's errors;
0.05 M on the thresholds loses fewer than a tenth of all answers.
Output: juniper_37_tolerance.txt
"""
import sys

import numpy as np

import juniper_34_program as pg
from juniper_levels import HERE

X, V, TH, TOP, ANS, n = pg.X, pg.R, pg.TH, pg.TOP, pg.ANS, pg.n
rng = np.random.default_rng(1320)
tr = np.argsort(X, 1)[:, -2]
ok = np.sort(X, 1)[:, -2] > 0
M_ = X[:, :9].max(1)
net = ANS[:, 9]
nw = ok & (net != tr)
out = [f"{n} sequences, {ok.sum()} with a positive runner-up, network wrong in {nw.sum()}.  Read-out at the last step from the network's units after step 8.",
       "   noise (sd, units of M) on              = network   same wrong input, of the network's errors   of the read-out's errors"]
for what in ("remembered values", "the maximum's and the runner-up's remembered values only", "thresholds and top", "one common shift of all remembered values"):
    for sig in (0.0, 0.01, 0.02, 0.03, 0.05, 0.1):
        rho = V[:, 8, :].copy(); th = TH[:, 8].copy(); top = TOP[:, 8].copy()
        if what == "remembered values":
            rho[:, :9] += rng.standard_normal((n, 9)) * sig * M_[:, None]
        elif what.startswith("the maximum"):
            order = np.argsort(-X[:, :9], 1)
            for c in (0, 1):
                rho[np.arange(n), order[:, c]] += rng.standard_normal(n) * sig * M_
        elif what == "thresholds and top":
            th += rng.standard_normal((n, 4)) * sig * M_[:, None]; top += rng.standard_normal(n) * sig * M_
        else:
            rho[:, :9] += (rng.standard_normal(n) * sig * M_)[:, None]
        pr = pg.readout(9, rho, th, top, X[:, 9])
        pw = ok & (pr != tr)
        out.append(f"   {sig:5.2f} on {what:58s} {np.mean(pr[ok] == net[ok]):.3f}   {np.mean(pr[nw] == net[nw]):.3f}   {np.mean(pr[pw] == net[pw]):.3f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_37_tolerance{pg.TAG}.txt").write_text(txt + "\n", encoding="utf-8")
