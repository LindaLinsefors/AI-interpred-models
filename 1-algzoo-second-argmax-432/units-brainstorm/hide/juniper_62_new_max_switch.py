"""Juniper, 2026-12-31 (01:32).  Recomputation of Alder's finding of 01:29: the sag of neuron 4's threshold makes up for
the late end of the release.  My own code; I have not opened Builder/hide/late_release.py.

Alder (mail): with the next input at M + eps (M - S), the trained network "starts naming the old maximum" at eps = 0.05, 0.00,
0.04, 0.02, 0.00, 0.01, -0.03 for ages 1 to 7, so it recognises a new maximum on time, although an input that just beats an old
maximum releases it only to 65 to 75% (my juniper_60).  If, for the one step in which the newcomer arrives, neuron 4 holds
w4 (x - M)+ instead of w4 (x - top)+, the switch comes late: 0.09, 0.03, 0.09, 0.10, 0.15, 0.23, 0.16.

Here.  States: natural prefixes with S > 0.2 M; e = steps since the maximum arrived, counted at the step of the next input
(Alder's "age" may be e or e - 1; both rows are printed so that either can be compared).
A. For each state the switch point: the smallest eps from which on the network names the old maximum (bisection between -0.5
   and 1.5; below it, it names the newcomer or another input).  Median by e, and the share of states that switch within
   +-0.05.  Network, and the variant with neuron 4 = w4 (x - M)+ at that step.
B. At eps = 0.05, the score of the old maximum minus the score of the newcomer, in units of M - S (ratio of means), split
   exactly: linear part (comparators without ReLU, neuron 4 at 0) + comparators switched off + neuron 4.  And what neuron 4's
   part would be with its threshold at M.

Guesses written before running:
 - Alder's two rows reproduce within 0.03 at every age under one of the two readings of "age".
 - Neuron 4's part at eps = 0.05 is 0.2 to 0.3 of M - S at e = 5 to 7 and under 0.08 at e = 1 to 3; with the threshold at M it
   would be under 0.06 everywhere; and without the difference the old maximum would be behind the newcomer at e = 5 to 7.
Output: juniper_62_new_max_switch.txt  (python -B juniper_62_new_max_switch.py [seed])

Outcome (01:33, seeds 1362 and 1462 agree to 0.001).  Alder's "age" is my e.
 - Both rows reproduce: network 0.05, 0.00, 0.03, 0.01, 0.01, 0.01, -0.02 (largest difference from Alder's 0.01); with neuron 4
   at M 0.08, 0.04, 0.08, 0.10, 0.14, 0.21, 0.13 (largest difference 0.03).  First guess held.
 - Second guess: sizes wrong, direction right.  Neuron 4's part at eps = 0.05 is 0.07, 0.09, 0.11, 0.20, 0.33, 0.43, 0.44 of
   M - S (I had said 0.2 to 0.3 at e = 5 to 7 and under 0.08 at 1 to 3); with the threshold at M it would be 0.045 everywhere;
   without the difference the old maximum would be behind the newcomer by 0.08, 0.18, 0.30, 0.19 at e = 4 to 7 (held).
 - The sag on natural states is larger than after a single 1: 0.03, 0.05, 0.07, 0.17, 0.30, 0.42, 0.43 of M - S (ratio of means).
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1362
N = 300_000
rng = np.random.default_rng(SEED)
X = rng.standard_normal((N, 10))
CMP = [1, 6, 7, 8]


def named_old_max(h, x, row, at_M=None):
    """True where the old maximum (score row `row`) is named after input x.  at_M: if given, neuron 4 holds w4 (x - M)+."""
    pre = h @ W.T + x[:, None] * w
    hh = np.maximum(pre, 0)
    if at_M is not None:
        hh[:, 4] = w[4] * np.maximum(x - at_M, 0)
    sc = hh @ U.T
    return sc.argmax(1) == row, pre, hh


res = {e: [] for e in range(1, 8)}
for te in range(2, 10):
    P = X[:, :te]
    order = np.argsort(-P, 1)
    pM = order[:, 0]
    M, S = P[np.arange(N), pM], P[np.arange(N), order[:, 1]]
    e_all = te - pM
    for e in range(1, min(te, 7) + 1):
        ev = np.flatnonzero((S > 0.2 * M) & (e_all == e))
        if len(ev) < 50:
            continue
        h = np.zeros((len(ev), 16))
        for t in range(te):
            h = step(h, X[ev, t])
        Mv, L = M[ev], (M - S)[ev]
        row = np.full(len(ev), 9 - e)
        valid = np.zeros(10, bool); valid[9 - te:] = True           # existing places at step te
        cols = {}
        for name, atM in (("net", None), ("n4M", Mv)):
            def cond(eps, atM=atM):
                pre = h @ W.T + (Mv + eps * L)[:, None] * w
                hh = np.maximum(pre, 0)
                if atM is not None:
                    hh[:, 4] = w[4] * np.maximum(Mv + eps * L - atM, 0)
                sc = hh @ U.T
                sc[:, ~valid] = -np.inf
                return sc.argmax(1) == 9 - e
            lo, hi = np.full(len(ev), -0.5), np.full(len(ev), 1.5)
            ok = cond(hi) & ~cond(lo)
            for _ in range(30):
                mid = (lo + hi) / 2
                c = cond(mid)
                hi = np.where(c, mid, hi); lo = np.where(c, lo, mid)
            cols[name] = np.where(ok, hi, np.nan)
        # part B at eps = 0.05
        x = Mv + 0.05 * L
        pre = h @ W.T + x[:, None] * w
        hh = np.maximum(pre, 0)
        dU = (U[9 - e] - U[9]) / 62
        tot = hh @ dU
        cmp_part = -(np.minimum(pre[:, CMP], 0) @ dU[CMP])
        n4 = hh[:, 4] * dU[4]
        n4M = w[4] * np.maximum(x - Mv, 0) * dU[4]
        top = -(h @ W[4]) / w[4]
        res[e].append(np.column_stack([cols["net"], cols["n4M"], tot, tot - cmp_part - n4, cmp_part, n4, n4M, (Mv - top), L]))

out = [f"N(0,1), {N:,} sequences, seed {SEED}; states with S > 0.2 M; e = steps since the maximum arrived, at the step of the next input (the state's own age is e - 1)."]
out.append("")
out.append("A. Switch point: smallest eps from which the old maximum is named when the next input is M + eps (M - S).")
out.append("   e | states | network: median, quartiles, share within +-0.05, share with no switch | neuron 4 = w4 (x - M)+ at that step: median, quartiles | sag of neuron 4's threshold below M, ratio of means, in leads")
for e in range(1, 8):
    a = np.vstack(res[e])
    q = lambda v: np.nanquantile(v, [0.25, 0.5, 0.75])
    qn, qm = q(a[:, 0]), q(a[:, 1])
    out.append(f"   {e} | {len(a):7d} | {qn[1]:+.3f}  [{qn[0]:+.3f}, {qn[2]:+.3f}]  {np.nanmean(np.abs(a[:, 0]) < 0.05):.2f}  {np.mean(np.isnan(a[:, 0])):.3f} | {qm[1]:+.3f}  [{qm[0]:+.3f}, {qm[2]:+.3f}] | {a[:, 7].mean() / a[:, 8].mean():.3f}")
out.append("")
out.append("B. Next input at M + 0.05 (M - S).  Score of the old maximum minus score of the newcomer, in units of M - S (ratio of means).")
out.append("   e | difference | linear part | comparators switched off | neuron 4 | neuron 4 if its threshold were at M | difference without the sag's share | points of neuron 4's reading per unit, (U[9-e,4] - U[9,4]) w4 / 62")
for e in range(1, 8):
    a = np.vstack(res[e])
    Lm = a[:, 8].mean()
    m = a[:, 2:7].mean(0) / Lm
    out.append(f"   {e} |   {m[0]:+.3f}   |   {m[1]:+.3f}    |        {m[2]:+.3f}           |  {m[3]:+.3f}  |        {m[4]:+.3f}                       |        {m[0] - m[3] + m[4]:+.3f}                    |   {(U[9 - e, 4] - U[9, 4]) * w[4] / 62:+.2f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_62_new_max_switch{'' if SEED == 1362 else '_seed' + str(SEED)}.txt").write_text(txt + "\n", encoding="utf-8")
