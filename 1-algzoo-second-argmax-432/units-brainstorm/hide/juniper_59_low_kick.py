"""Juniper, 2026-12-30 (17:58).  What is a comparator threshold at the runner-up for?  One kick removed.

After juniper_58: a new runner-up updates the comparators only through the comparators it passes, and a stale lead costs
nothing when a larger input comes later.  New guess: the low threshold is needed for the newcomer itself.  A runner-up that
arrives one or two steps after the maximum lands where the ceiling dips (my roof table: -0.07 leads above S at the younger
neighbour, 0.63 two places away, above M from three places on).  The comparator whose threshold sits at the old runner-up is
switched off by the newcomer; without that, the dip would cut the newcomer off near the old runner-up's value.

Test.  Event at step t: x_t is a new runner-up (S_prev+ < x_t < M, neuron 4 silent), maximum e steps old.  At step t + 1 (input 0)
a group of receiving neurons is given the comparators' activities of step t WITHOUT the ReLU (a passed comparator is negative
instead of 0), as if no threshold had been passed.  Everything else is as in the network.  Receivers:
   core     comparators 1, 6, 7, 8 and neuron 2 (their thresholds are then not reset)
   neuron 5 (it then sees the whole of x_t through comparators 7 and 8)
   belt     neurons 0, 3, 10..15
   all      all sixteen
Read: the newcomer's remembered value one and two steps later (linear reading, reading ages 2 and 3), against the network's;
who is named after two inputs of 0 (right: the newcomer); the maximum's remembered value.

Guesses written before running:
 P1  e = 1, receivers = core: the newcomer is remembered lower than in the network by at least 0.3 (x_t - S_prev+) on average,
     and after two zeros it is named in under 70% of events (network: over 97%).
 P2  e = 3 and 4, core: the newcomer's remembered value changes by under 0.05 M and the named input in under 3% of events; what
     changes is the maximum's remembered value (it is not lifted).
 P3  receiver = neuron 5 alone, e = 1: the newcomer is remembered HIGHER than in the network, by at least 0.1 (x_t - S_prev+).
 P4  belt alone at e = 1: a smaller effect on the newcomer than core alone.
Output: juniper_59_low_kick.txt  (python -B juniper_59_low_kick.py [seed])

Outcome (18:04, added after the runs on seeds 1359 and 1459; the guesses above were not changed).  The column 'of the rise' was
first a mean of per-event ratios and differed between the seeds where the rise is small (-1.32 against -1.01); it is now the
ratio of the two means.  Two columns were added after the first run: the ceiling at the newcomer's place, and its deficit.
 P1 held: at e = 1 without the reset in the core the newcomer is remembered 0.11 M (u < 0.5) and 0.40 M (u >= 0.5) lower, the
    ceiling at its place is below its own value in 68% and 100% of events, and after two zeros it is named in 58% and 66%
    (network 90% and 99.9%).
 P2 FAILED: at e = 3 and 4 the newcomer is also remembered lower (0.05 / 0.21 M and 0.03 / 0.11 M) and 3 to 5% of answers change
    for u < 0.5; the ceiling there stays far above its value, the deficit is what changes.  The answers change far less than
    at e = 1.
 P3 held (+0.13 M at e = 1), P4 held (belt alone: -0.02 to -0.04 M), with one surprise: belt alone at e = 1, u >= 0.5 makes the
    network name the MAXIMUM in 37%.
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1359
N = 600_000
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
CMP = [1, 6, 7, 8]
GROUPS = {"network": [], "core": [1, 6, 7, 8, 2], "neuron 5": [5], "belt": [0, 3, 10, 11, 12, 13, 14, 15], "all": list(range(16))}
relu = lambda z: np.maximum(z, 0)

rng = np.random.default_rng(SEED)
X = rng.standard_normal((N, 10))


def read(h, age):
    """Linear reading of the place that has age `age` in state h: remembered value, ceiling (comparators' part)."""
    h1 = step(h, np.zeros(len(h)))
    s0 = h1 @ U.T
    a1 = np.broadcast_to(np.asarray(age) + 1, (len(h),))
    i = np.arange(len(h))
    dU = (U[9 - a1] - U[9]) / beta[a1][:, None]
    r = (s0[i, 9 - a1] - s0[:, 9]) / beta[a1]
    C = np.einsum("ij,ij->i", h1[:, CMP], dU[:, CMP])
    return r, C


def named(h, T):
    """Age of the input named in state h after step T (existing places only)."""
    sc = h @ U.T
    sc[:, :9 - T] = -np.inf
    return 9 - sc.argmax(1)


rec = {}
for te in range(2, 8):
    P = X[:, :te]
    order = np.argsort(-P, 1)
    pM = order[:, 0]
    M = P[np.arange(N), pM]
    Sp = np.maximum(P[np.arange(N), order[:, 1]], 0)
    pSp = order[:, 1]
    x = X[:, te]
    ev = np.flatnonzero((M > 0) & (x < M) & (x > Sp))
    hp = np.zeros((len(ev), 16))
    for t in range(te):
        hp = step(hp, X[ev, t])
    pre = hp @ W.T + x[ev][:, None] * w
    keep = pre[:, 4] <= 0                                    # neuron 4 silent
    ev, hp, pre = ev[keep], hp[keep], pre[keep]
    h = relu(pre)
    hU = h.copy(); hU[:, CMP] = pre[:, CMP]                  # comparators without the ReLU
    passed = (pre[:, CMP] < 0)
    e = te - pM[ev]
    pre1, preU = h @ W.T, hU @ W.T
    base = None
    for name, rows in GROUPS.items():
        p1 = pre1.copy(); p1[:, rows] = preU[:, rows]
        h1 = relu(p1); h2 = step(h1, np.zeros(len(h1)))
        r2, C2 = read(h1, 1)                                 # newcomer, reading age 2
        r3, C3 = read(h2, 2)                                 # newcomer, reading age 3
        ok = e + 2 <= 9
        rM = np.full(len(ev), np.nan)
        for ee in np.unique(e[ok]):
            g = e == ee
            rM[g] = read(h1[g], ee + 1)[0]
        ag = named(h2, te + 2)
        who = np.where(ag == 2, 0, np.where(ag == e + 2, 1, np.where((ag == te + 2 - pSp[ev]) & (Sp[ev] > 0), 2, np.where(ag <= 1, 3, 4))))
        d = dict(r2=r2, r3=r3, C2=C2, C3=C3, rM=rM, who=who)
        if name == "network":
            base = d
            rec.setdefault("ev", []).append(dict(e=e, M=M[ev], x=x[ev], Sp=Sp[ev], npass=passed.sum(1), p8=passed[:, 3], p6=passed[:, 1], p1=passed[:, 0], p7=passed[:, 2]))
        rec.setdefault(name, []).append(d)

cat = lambda name, k: np.concatenate([a[k] for a in rec[name]])
e, M, x, Sp, npass = (cat("ev", k) for k in ("e", "M", "x", "Sp", "npass"))
u = (x - Sp) / (M - Sp)
out = [f"N(0,1), {N:,} sequences, seed {SEED}.  Events: a new runner-up below neuron 4's threshold, maximum e steps old: {len(e):,}."]
out.append("At step t + 1 the receivers get the comparators' activities of step t without the ReLU.  Remembered values in units of M; 'of the rise' = divided by x_t - S_prev+.")
out.append("")
out.append("   e   u       events  passed: none 1 2+ (share) | receivers | newcomer remembered at x_t + ... one step later | two steps later | change against the network, of the rise | newcomer named after two zeros | else: maximum, previous runner-up, the zero, another | maximum's remembered value, change in units of the old lead")
for ee in range(1, 8):
    for lo, hi in ((0, 0.5), (0.5, 1.0001)):
        g = (e == ee) & (u >= lo) & (u < hi)
        if g.sum() < 300:
            continue
        first = True
        for name in GROUPS:
            r2, r3, rM, who, C3 = (cat(name, k)[g] for k in ("r2", "r3", "rM", "who", "C3"))
            b3, bM = cat("network", "r3")[g], cat("network", "rM")[g]
            head = f"   {ee}   {lo:.1f}-{min(hi, 1):.1f} {g.sum():7d}   {np.mean(npass[g] == 0):.2f} {np.mean(npass[g] == 1):.2f} {np.mean(npass[g] >= 2):.2f}" if first else " " * 43
            sh = [np.mean(who == k) for k in range(5)]
            out.append(f"{head}        | {name:9s} |          {np.mean((r2 - x[g]) / M[g]):+.3f}                      |     {np.mean((r3 - x[g]) / M[g]):+.3f}     |          {np.mean(r3 - b3) / np.mean(x[g] - Sp[g]):+.3f}                  |"
                       f"        {sh[0]:.3f}               |      {sh[1]:.3f}    {sh[2]:.3f}    {sh[3]:.3f}    {sh[4]:.3f}             |    {np.nanmean((rM - bM) / (M[g] - Sp[g])):+.3f}"
                       f"   | ceiling at the newcomer's place two steps later minus x_t: {np.mean((C3 - x[g]) / M[g]):+.3f} M (below x_t in {np.mean(C3 < x[g]):.2f}); deficit there {np.mean((C3 - r3) / M[g]):+.3f}")
            first = False
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_59_low_kick{'' if SEED == 1359 else '_seed' + str(SEED)}.txt").write_text(txt + "\n", encoding="utf-8")
