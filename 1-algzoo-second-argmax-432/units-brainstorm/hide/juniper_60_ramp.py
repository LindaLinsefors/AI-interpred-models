"""Juniper, 2026-12-30 (18:08).  The lift of the maximum as a function of where the next input lands.

Alder's rule (1) for a hand-built network: when an input x arrives, the maximum's remembered value rises by
1.07 clip(x - S, 0, M - S): a ramp that starts at the runner-up and stops at the maximum.  Alder's guess about the trained
network: comparators between S and M start the ramp, "comparators above M stop the release from finishing before the input
reaches M".  juniper_58 part C gave the ramp from my tables (K from the weights, p from a single 1).  Here it is measured.

Event at step t: any input x_t above the previous runner-up S_prev+ (new runner-up or new maximum), maximum M positive and e
steps old at that step, u = (x_t - S_prev+) / (M - S_prev+).  Lift = remembered value of that (old) maximum one step after the
event minus before it (linear reading after one more 0 in both), divided by the old lead M - S_prev+.  Mean by e and by u.
Beside it: the ramp from the tables, sum_n K_n(e) (u - p_n(e))+ over comparators 7, 1, 6, 8 and neuron 4.

Guess written before running: for e = 2, 3, 4 the measured lift is within 0.1 of the tables' ramp at every u up to 1.5, starts
below u = 0.2 and is flat (changes by under 0.1) beyond u = 1.2; for e = 5, 6, 7 it is under 0.05 up to u = 0.4, and at u = 1.0
it is between 0.45 and 0.75, so an input that just beats an old maximum releases it only in part.
Output: juniper_60_ramp.txt  (python -B juniper_60_ramp.py [seed])
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1360
N = 600_000
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
tb = np.load(HERE / "juniper_32_tables.npz")
KA, PL = tb["KA"], tb["PL"]
rng = np.random.default_rng(SEED)
X = rng.standard_normal((N, 10))
EDGES = np.arange(0, 1.61, 0.1)


def read(h, age):
    h1 = step(h, np.zeros(len(h)))
    s0 = h1 @ U.T
    return (s0[:, 9 - (age + 1)] - s0[:, 9]) / beta[age + 1]


acc = {e: [] for e in range(1, 8)}
for te in range(2, 9):
    P = X[:, :te]
    order = np.argsort(-P, 1)
    pM = order[:, 0]
    M = P[np.arange(N), pM]
    Sp = np.maximum(P[np.arange(N), order[:, 1]], 0)
    x = X[:, te]
    for e in range(1, min(te, 7) + 1):
        ev = np.flatnonzero((M > 0) & (x > Sp) & (te - pM == e) & (M - Sp > 0.2 * M))
        if len(ev) == 0 or e + 2 > 9:
            continue
        h = np.zeros((len(ev), 16))
        for t in range(te):
            h = step(h, X[ev, t])
        before = read(h, e - 1)                              # the maximum has age e - 1 in the state before the event
        after = read(step(h, x[ev]), e)
        L = M[ev] - Sp[ev]
        acc[e].append(np.column_stack([(x[ev] - Sp[ev]) / L, (after - before) / L]))

out = [f"N(0,1), {N:,} sequences, seed {SEED}; events with an old lead above 0.2 M.  Lift of the maximum's remembered value one step after an input at share u of the old lead above the previous runner-up (u > 1: a new maximum), in units of the old lead."]
out.append("   u from-to:      " + " ".join(f"{a:.1f}-{b:.1f}" for a, b in zip(EDGES[:-1], EDGES[1:])))
for e in range(1, 8):
    a = np.vstack(acc[e])
    k = np.digitize(a[:, 0], EDGES) - 1
    meas = [a[k == i, 1].mean() if (k == i).sum() >= 50 else np.nan for i in range(len(EDGES) - 1)]
    mid = (EDGES[:-1] + EDGES[1:]) / 2
    ramp = [sum(KA[n, e] * max(u - PL[n, e - 1], 0) for n in range(5)) for u in mid]
    out.append(f"   e = {e} measured  " + " ".join(f"{v:+7.2f}" for v in meas) + f"    ({len(a):,} events)")
    out.append(f"         tables    " + " ".join(f"{v:+7.2f}" for v in ramp))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_60_ramp{'' if SEED == 1360 else '_seed' + str(SEED)}.txt").write_text(txt + "\n", encoding="utf-8")
