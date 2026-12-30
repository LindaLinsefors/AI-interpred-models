"""Juniper, 2026-12-30 (angle 'run the explanation').  Nudge the state itself: do the units still give the answer?

juniper_37 added noise to the READINGS (remembered values) and re-read the answer.  Here the network's STATE after step 8
is changed: a random pattern on the eight belt neurons (0, 3, 10-15), scaled to a size s x M, clipped at zero.  Then
  (a) the real network reads x_9 from the changed state;
  (b) the units are measured again on the changed state (remembered values by the linear reading, thresholds and top by
      bisection) and the read-out rule of juniper_32 is applied to them.
If the units carry what the answer depends on, (a) and (b) agree as often as without a change (99.2%), whatever the size;
and the share of answers that change should follow the size of the change in the remembered values as in juniper_37.
Control: a random pattern on the comparators and neuron 2, of a size that changes the thresholds but hardly the remembered values.
Guess written before running: (a) and (b) agree in more than 98% at every size; a belt pattern that moves the remembered values
by 0.02 M rms changes 3 to 6% of the answers.
Output: juniper_40_nudge.txt
"""
import sys

import numpy as np

import juniper_34_program as pg
from juniper_levels import HERE, U, levels, step, w

d = np.load(HERE / "juniper_30_units_data.npz")
X, H, V0, ANS = d["X"], d["H"], d["V"], d["ANS"]
n = 12000
X, H, V0, ANS = X[:n], H[:n], V0[:n], ANS[:n]
pg.n = n                                                   # the read-out of juniper_34 on this smaller sample
rng = np.random.default_rng(1330)
BELT, CORE = [0, 3, 10, 11, 12, 13, 14, 15], [1, 6, 7, 8, 2]
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
ok = np.sort(X, 1)[:, -2] > 0
M_ = X[:, :9].max(1)
order = np.argsort(-X[:, :9], 1)
idx = np.arange(n)
x9 = X[:, 9]


def units(h):
    lv = levels(h, claimed=False)
    s0 = step(h, np.zeros(n)) @ U.T
    V = np.full((n, 10), np.nan)
    for j in range(9):
        V[:, 8 - j] = (s0[:, 9 - (j + 1)] - s0[:, 9]) / beta[j + 1]
    return V, np.column_stack([lv["L7"], lv["L1"], lv["L6"], lv["L8"]]), lv["L4"]


out = [f"{n} sequences ({ok.sum()} with a positive runner-up).  State after step 8 changed, then x_9 read.",
       "   pattern on        size   rms change of the remembered value (M): runner-up, maximum, others | of thresholds | answers changed | read-out = changed network | share clipped"]
V, TH, TOP = units(H[:, 8])
base_net = (step(H[:, 8], x9) @ U.T).argmax(1)
base_ro = pg.readout(9, V, TH, TOP, x9)
out.append(f"   nothing           0      -                                                                              0.000             {np.mean(base_ro[ok] == base_net[ok]):.4f}")
for name, cols, sizes in (("belt", BELT, (0.1, 0.25, 0.5, 1.0, 2.0)), ("comparators + 2", CORE, (0.25, 0.5, 1.0))):
    for s in sizes:
        dh = np.zeros((n, 16))
        dh[:, cols] = rng.standard_normal((n, len(cols))) * (s * M_)[:, None]
        hp = np.maximum(H[:, 8] + dh, 0)
        clipped = np.mean((H[:, 8] + dh)[:, cols] < 0)
        Vp, THp, TOPp = units(hp)
        net = (step(hp, x9) @ U.T).argmax(1)
        ro = pg.readout(9, Vp, THp, TOPp, x9)
        dv = (Vp - V) / M_[:, None]
        r_s = np.sqrt(np.nanmean(dv[idx, order[:, 1]][ok] ** 2)); r_m = np.sqrt(np.nanmean(dv[idx, order[:, 0]][ok] ** 2))
        mask = np.ones((n, 9), bool); mask[idx[:, None], order[:, :2]] = False
        r_o = np.sqrt(np.nanmean(dv[:, :9][ok][mask[ok]] ** 2))
        r_t = np.sqrt(np.nanmean(((THp - TH) / M_[:, None])[ok] ** 2))
        out.append(f"   {name:16s} {s:5.2f}   {r_s:.3f}, {r_m:.3f}, {r_o:.3f}                                           | {r_t:.3f}        | {np.mean(net[ok] != base_net[ok]):.3f}           | {np.mean(ro[ok] == net[ok]):.4f}                     | {clipped:.3f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_40_nudge.txt").write_text(txt + "\n", encoding="utf-8")
