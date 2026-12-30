"""Juniper, 2026-12-30 (units brainstorm, angle 'run the explanation').  The network's units, measured at every step.

For N(0,1) sequences and every step t = 0..9 (state h_t, after x_0..x_t):
  V[s, t, i]   remembered value of the input at position i <= t, linear reading: give the network one more input of 0 and
               take (score of i - score of that newest place) / beta(age), beta = what one unit of the newest input is
               worth against a place of that age (61-62 points).  Equal to the crossing value R whenever no comparator
               threshold lies between 0 and R, and defined for every input.  This is the one the later scripts use.
  R[s, t, i]   the crossing value by bisection: the next input above it (and below neuron 4's level) outscores input i at
               step t+1.  nan where there is no such crossing (1-3% of old inputs, often the network's answer) or i > t.
  F[s, t]      the floor: the next input above it makes neuron 5 fire one step later (bisection)
  TOP[s, t]    neuron 4's level;  TH[s, t, k] the levels of comparators 7, 1, 6, 8;  XSTAR[s, t] the next input above it is named
  ANS[s, t]    the position the network names if the sequence ends at step t;  H[s, t] the state itself (for diagnosis only)
History: a first attempt to define R above neuron 4's level by holding neuron 4 silent in the bisection (15:22) gave
nonsense (several crossings); dropped.
Nothing here is a result; juniper_31 onwards use it.  Output: juniper_30_units_data.npz (kept beside this script).
"""
import sys

import numpy as np

from juniper_levels import HERE, U, levels, sample, step, w

n = int(sys.argv[1]) if len(sys.argv) > 1 else 30_000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1300
X = sample(n, seed=SEED)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
R = np.full((n, 10, 10), np.nan); V = R.copy()
F = np.full((n, 10), np.nan); TOP = F.copy(); XSTAR = F.copy()
TH = np.full((n, 10, 4), np.nan)
ANS = np.zeros((n, 10), int)
H = np.zeros((n, 10, 16))
h = np.zeros((n, 16))
for t in range(10):
    h = step(h, X[:, t])
    H[:, t] = h
    sc = h @ U.T                                       # row 9 - a is the input a steps old
    ANS[:, t] = sc[:, 9 - t:].argmax(1)                # position among 0..t
    lv = levels(h, n_old=min(t + 1, 9))
    F[:, t], TOP[:, t], XSTAR[:, t] = lv["L5"], lv["L4"], lv["xstar"]
    TH[:, t] = np.column_stack([lv["L7"], lv["L1"], lv["L6"], lv["L8"]])
    s0 = step(h, np.zeros(n)) @ U.T                    # scores after one more input of 0
    for j in range(min(t + 1, 9)):                     # column j: the input that arrived j+1 steps before the next one
        R[:, t, t - j] = lv["C"][:, j]
        V[:, t, t - j] = (s0[:, 9 - (j + 1)] - s0[:, 9]) / beta[j + 1]
    print("step", t, "done", flush=True)
np.savez_compressed(HERE / f"juniper_30_units_data{'' if SEED == 1300 else '_seed' + str(SEED)}.npz", X=X, R=R, V=V, F=F, TOP=TOP, XSTAR=XSTAR, TH=TH, ANS=ANS, H=H)
both = np.isfinite(R) & np.isfinite(V)
print("saved", n, "sequences; crossing found for", np.isfinite(R[:, 8, :9]).mean().round(3), "of old inputs at t = 8; median |V - R|:", np.median(np.abs(V - R)[both]).round(4),
      "; 90%:", np.quantile(np.abs(V - R)[both], 0.9).round(4))
