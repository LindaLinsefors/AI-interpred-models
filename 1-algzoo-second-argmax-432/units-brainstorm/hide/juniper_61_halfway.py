"""Juniper, 2026-12-30 (18:12).  Why an input halfway between S and M loses at 4, 8 and 9 steps after a swap.

what_it_remembers.md, section 4: with only the pointer (clock mode) or only the list (short clock, 2nd and 3rd harmonic,
alternating) taken from the sequence B in which the two largest inputs have exchanged places, a next input halfway between S
and M "is named less often ... Otherwise the network names the input that the pointer points at.  This happens mostly when
that input arrived 4, 8 or 9 steps ago, and we don't know why."  (My numbers, juniper_50_page_checks.txt part c.)

Here the score of the pointed-at input minus the score of the newcomer, at the step the newcomer arrives, is split exactly:
   difference = linear part + sum over the comparators the newcomer switches off + neuron 4's part
linear part: the same step with the comparators' ReLU removed and neuron 4 held at 0, i.e. as if no threshold had been passed;
comparator n's part: -(U[place, n] - U[newest, n]) x (its negative pre-activation);  neuron 4's: (U[place, 4] - U[newest, 4]) h_4.
All in units of the lead M - S (score / 62, mean over the pairs of a row, divided by their mean lead; my first run took the
mean of per-pair ratios, which pairs with a small lead dominate, and gave parts of up to 3.5 leads).  The newcomer is ahead by 0.5 leads if the pointed-at input counts as S.
Same pairs as juniper_50 part c (120,000 sequences of 9, seed 1341; calm pairs; negative activities of a mixed state set to 0).

Guess written before running: the pointed-at input wins where the comparators' parts add up to more than the linear part is
negative.  I expect the sum of the comparators' parts above 0.5 leads at 4, 8 and 9 steps and below 0.3 at 3, 5, 6, 7; at 4 it
is comparator 8 that is switched off, at 8 and 9 comparator 1 (they are the two whose thresholds come down to the runner-up).
And in the untouched network the same parts are there, but the maximum starts 0.13 M lower, so it stays behind.
Output: juniper_61_halfway.txt; with the argument raw (negative activities of the mixed states left in) juniper_61_halfway_raw.txt;
juniper_61_halfway_first_run.txt is the first output, with means of per-pair ratios, kept because it was wrong in an instructive way.

Outcome (added after the runs; the laptop slept from 18:14 to 23:16 in the middle).  Half right.
 - Comparators' parts at the pointed-at place, pointer from B, by steps 3..9: +0.65 +0.48 +0.05 +0.04 +0.05 +0.21 +0.59 leads.
   So 4 (comparator 8) and 9 (comparator 1) as guessed; 8 only 0.2 (comparator 6); and 3 is NOT below 0.3.
 - What I had not thought of: the pointer itself adds to the place it points at when that place is old (-0.04 -0.05 +0.01
   +0.11 +0.21 +0.30 +0.34 leads at 3..9 steps), and at 5 and 6 steps the belt's ReLUs (neurons 11 and 10, the ceilings of those
   places) take 0.24 and 0.51 leads off.  Second table.
 - Which ages lose depends on how the mixed state's negative activities are treated: set to zero, the pointed-at input is named
   in 2, 40, 5, 3, 4, 52, 82% at 3..9 steps; left in, 69, 37, 5, 3, 35, 66, 82%.  Setting them to zero lowers that place's list
   entry by 0.2 leads at 3 steps and 0.5 at 7.
 - The last sentence of the guess holds, and more exactly: in the untouched network the maximum's list entry is lower than a
   runner-up's by 0.21 0.22 0.17 0.42 0.71 0.90 1.05 leads at 3..9 steps, which absorbs these gains.
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, sample, step, w
import modes as md

ORD = md.ORD
CMP = [7, 1, 6, 8]
RAW = len(sys.argv) > 1 and sys.argv[1] == "raw"          # raw: leave the mixed states' negative activities in (added 18:15)
clip0 = (lambda v: v) if RAW else (lambda v: np.maximum(v, 0))


def proj(names):
    Q = np.zeros((16, 16))
    for nm in names:
        Pm = np.outer(md.RIGHT[nm], md.LEFT[nm])
        Q[np.ix_(ORD, ORD)] += 2 * Pm.real if md.IS_COMPLEX[nm] else Pm.real
    return Q


QP, QL = proj(["clock"]), proj(["short", "h2", "h3", "alt"])
T = 9
Z = sample(120_000, seed=1341)[:, :T]
m = len(Z); jd = np.arange(m)
order = np.argsort(-Z, 1)
pm, ps = order[:, 0], order[:, 1]
Mz, Sz = Z[jd, pm], Z[jd, ps]
ZB = Z.copy(); ZB[jd, pm], ZB[jd, ps] = Sz, Mz


def run(Y):
    h = np.zeros((len(Y), 16))
    for t in range(T):
        h = step(h, Y[:, t])
    return h


hA, hB = run(Z), run(ZB)
calm = (hA[:, [4, 5, 9]].max(1) == 0) & (hB[:, [4, 5, 9]].max(1) == 0) & (Sz > 0.2 * Mz) & (np.maximum(pm, ps) <= T - 3)
x = Sz + 0.5 * (Mz - Sz)
L = Mz - Sz
out = [f"Calm pairs: {int(calm.sum())}.  Probe: a next input halfway between S and M.  Parts of (score of the pointed-at input - score of the newcomer) / 62 / lead."]
out.append("   age = steps since the pointed-at input arrived, at the probe |  pairs | pointed-at named, newcomer named | difference | linear part | comparators' parts: 7, 1, 6, 8 | neuron 4's | share of pairs in which the newcomer switches off 7, 1, 6, 8 | neuron 4 fires")
for name, h0, point in (("only the pointer from B (pointed-at: A's runner-up)", clip0(hA + (hB - hA) @ QP.T), ps),
                        ("only the list from B (pointed-at: A's maximum)", clip0(hA + (hB - hA) @ QL.T), pm),
                        ("nothing exchanged (pointed-at: the maximum)", hA, pm)):
    pre = h0 @ W.T + x[:, None] * w
    h = np.maximum(pre, 0)
    sc = h @ U.T
    ans = sc.argmax(1)
    dU = U[point] - U[9]                                      # row of the pointed-at input (position = row at the tenth step) minus the newest
    diff = np.einsum("ij,ij->i", h, dU) / 62                 # input units; divided by the mean lead of each row below (ratio of means:
    parts = np.column_stack([-dU[:, n] * np.minimum(pre[:, n], 0) for n in CMP] + [dU[:, 4] * h[:, 4]]) / 62   # per-pair ratios blow up at small leads)
    lin = diff - parts.sum(1)
    out.append("")
    out.append(name)
    for a in range(3, 10):
        g = calm & (T - point == a)
        if g.sum() < 150:
            continue
        Lm = L[g].mean()
        out.append(f"   {a} | {int(g.sum()):6d} | {np.mean(ans[g] == point[g]):.2f}  {np.mean(ans[g] == 9):.2f} | {diff[g].mean() / Lm:+.2f} | {lin[g].mean() / Lm:+.2f} | "
                   + " ".join(f"{parts[g, k].mean() / Lm:+.2f}" for k in range(4)) + f" | {parts[g, 4].mean() / Lm:+.2f} | "
                   + " ".join(f"{np.mean(pre[g, n] < 0):.2f}" for n in CMP) + f" | {np.mean(h[g, 4] > 0):.2f}")
# ---- second table (added 18:14): the whole difference split by where it comes from, fully linear pieces first
QV, QN = proj(["level", "runner"]), proj(["echo", "trans"])
NP = [n for n in range(16) if n not in (4, 5, 9)]
BELTN = [0, 2, 3, 10, 11, 12, 13, 14, 15]
out.append("")
out.append("The same difference split by source (ratio of means, in leads).  Pieces of the state before the probe, carried through one step without any ReLU:")
out.append("values (level, runner) | list (short clock, 2nd and 3rd harmonic, alternating) | pointer (clock) | newest (echo, transient) | the newcomer's own term | then what the ReLUs add: belt neurons and neuron 2 | comparators | pulse neurons | sum = difference")
for name, h0, point in (("only the pointer from B (pointed-at: A's runner-up)", clip0(hA + (hB - hA) @ QP.T), ps),
                        ("only the list from B (pointed-at: A's maximum)", clip0(hA + (hB - hA) @ QL.T), pm),
                        ("nothing exchanged (pointed-at: the maximum)", hA, pm),
                        ("nothing exchanged, the RUNNER-UP's place for comparison", hA, ps)):
    pre = h0 @ W.T + x[:, None] * w
    h = np.maximum(pre, 0)
    dU = (U[point] - U[9]) / 62
    pieces = [np.einsum("ij,ij->i", (h0 @ Q.T) @ W.T[:, NP], dU[:, NP]) for Q in (QV, QL, QP, QN)]
    pieces.append(x * (dU[:, NP] @ w[NP]))
    pieces.append(np.einsum("ij,ij->i", -np.minimum(pre[:, BELTN], 0), dU[:, BELTN]))
    pieces.append(np.einsum("ij,ij->i", -np.minimum(pre[:, [1, 6, 7, 8]], 0), dU[:, [1, 6, 7, 8]]))
    pieces.append(np.einsum("ij,ij->i", h[:, [4, 5, 9]], dU[:, [4, 5, 9]]))
    tot = np.einsum("ij,ij->i", h, dU)
    assert np.abs(sum(pieces) - tot)[calm].max() < 1e-6 * (1 + np.abs(tot[calm]).max()), np.abs(sum(pieces) - tot)[calm].max()
    out.append("")
    out.append(name)
    for a in range(3, 10):
        g = calm & (T - point == a)
        if g.sum() < 150:
            continue
        Lm = L[g].mean()
        out.append(f"   {a} | " + " | ".join(f"{q[g].mean() / Lm:+.2f}" for q in pieces) + f" | {tot[g].mean() / Lm:+.2f}")
out.append("")
out.append("Reading weights of the comparators for a place of that age against the newest place, (U[9 - age, n] - U[9, n]) |w_n| / 62, n = 7, 1, 6, 8 (a comparator switched off by an input v above its threshold adds this times v):")
for a in range(2, 10):
    out.append(f"   age {a}: " + " ".join(f"{(U[9 - a, n] - U[9, n]) * abs(w[n]) / 62:+.2f}" for n in CMP))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / ("juniper_61_halfway_raw.txt" if RAW else "juniper_61_halfway.txt")).write_text(txt + "\n", encoding="utf-8")
