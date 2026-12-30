"""Juniper, 2026-12-30.  The jobs test with a cut by NEURONS: comparators (ceilings) against belt (deficits).

juniper_48/49: remembered value = ceiling - deficit, ceiling = the comparators' part, deficit = what the belt holds.  After a
low input the network names the largest (ceiling - deficit); after an input above all thresholds the smallest deficit.
If these two are units, a transplant by neuron group should show it.  A = a history, B = the same with the two largest
exchanged; take one group of NEURONS from the state after B, the rest from the state after A.  (Activities are never negative
in A or B, so no mixed state here has a negative activity: nothing has to be clipped or left out.)
Predictions from the arithmetic of ceilings and deficits, written before running (16:25):
 - comparators 1, 6, 7, 8 from B:  NOW becomes B's answer (at least 80%), THEN (after 1.5 M) stays A's (at least 80%).
   The ceiling's dent moves to the other input, and the input left without a dent and without a deficit wins.
 - belt 0, 3, 10-15 from B:  NOW stays A's answer (at least 80%), THEN becomes B's (at least 80%).
 - in both mixes the named input's remembered value is too high by 0.3 to 0.5 M, so an input halfway between S and M is named
   in under 50% (intact: 94%).
 - neuron 2 with the comparators makes little difference (within 10 points).
Controls: both groups from B = all of B (calm states have the pulse neurons at 0); nothing = A.
Output: juniper_51_neuron_cut.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, sample, step

COMP, BELT = [1, 6, 7, 8], [0, 3, 10, 11, 12, 13, 14, 15]
on = np.ones(16, bool); on[[4, 5, 9]] = False
out = []
P = out.append


def run_all(seed):
    T = 9
    Z = sample(120_000, seed=seed)[:, :T]
    m = len(Z); jd = np.arange(m)
    order = np.argsort(-Z, 1)
    pm, ps = order[:, 0], order[:, 1]
    M, S = Z[jd, pm], Z[jd, ps]
    ZB = Z.copy(); ZB[jd, pm], ZB[jd, ps] = S, M

    def run(Y):
        h = np.zeros((len(Y), 16))
        for t in range(T):
            h = step(h, Y[:, t])
        return h

    hA, hB = run(Z), run(ZB)
    calm = (hA[:, [4, 5, 9]].max(1) == 0) & (hB[:, [4, 5, 9]].max(1) == 0) & (S > 0.2 * M) & (np.maximum(pm, ps) <= T - 3)
    a, b = hA[calm], hB[calm]
    pM, pS, M_, S_ = pm[calm], ps[calm], M[calm], S[calm]
    k = calm.sum()
    zero = np.zeros(k)
    P(f"seed {seed}: {k} calm pairs (both top inputs at least 2 steps old, no pulse neuron active, S > 0.2 M); 9 inputs read")
    P(f"   {'neurons taken from B':34s} | next input 0: names A's answer | B's answer | next input 1.5 M: A's | B's | halfway input: it is named | A's maximum | A's runner-up | remembered value of the input named after 0, minus S (mean, in M)")
    for name, cols in (("nothing (A)", []), ("comparators 1, 6, 7, 8", COMP), ("comparators and neuron 2", COMP + [2]), ("belt 0, 3, 10-15", BELT), ("belt and neuron 2", BELT + [2]),
                       ("neuron 2 alone", [2]), ("comparators and belt", COMP + BELT), ("all (B)", list(range(16)))):
        h = a.copy()
        h[:, cols] = b[:, cols]
        s0 = step(h, zero) @ U.T
        now = s0.argmax(1)
        then = (step(h, 1.5 * M_) @ U.T).argmax(1)
        half = (step(h, S_ + 0.5 * (M_ - S_)) @ U.T).argmax(1)
        best = np.delete(s0, 9, 1).max(1)                             # the old place named after a 0 (places 0..8)
        rv = (best - s0[:, 9]) / 61.8
        P(f"   {name:34s} |        {np.mean(now == pS):.2f}                  |    {np.mean(now == pM):.2f}    |        {np.mean(then == pM):.2f}           | {np.mean(then == pS):.2f} |"
          f"        {np.mean(half == 9):.2f}                |    {np.mean(half == pM):.2f}      |     {np.mean(half == pS):.2f}       |   {np.mean((rv - S_) / M_):+.3f}")
    P("")


run_all(1351)
run_all(1352)
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_51_neuron_cut.txt").write_text(txt + "\n", encoding="utf-8")
