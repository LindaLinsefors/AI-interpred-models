"""Juniper, 2026-12-30.  Why the belt's switches sit where they do: each is a bound on one place's remembered value.

juniper_46: neuron 0 is off when the maximum is 2 steps old (99.8%), neuron 11 at 5 (94%), neuron 10 at 6 (96%); neurons 3 and 15
are off in 25-50% of states at most ages.  Un-clipping neuron 0 raises the maximum's remembered value by 0.19 M.
Idea (from the output weights, written before running anything here, 16:07):
  The remembered value of an old input is (score of its place - score of the newest place) / 61.8 after one more input of 0.
  Read against the newest place, the place of age 2 gets from the belt only neuron 0, with a NEGATIVE weight; age 5 only
  neuron 11, age 6 only neuron 10.  So at those ages
        remembered value  =  ceiling  -  h_n / k_n ,      ceiling = the comparators' part (a mix of their four thresholds),
  and the neuron's zero is a CEILING on the remembered value of the input of that age.  Neuron 5 writes a new input's value by
  lowering neuron 0 (W[0,5] = -0.91): neuron 0 at zero means the input stands at the ceiling.  That would be the top of the
  window, in the weights.  Neurons 3 and 15 have POSITIVE weights on places of age 3 and 7-8: their zero would be a floor.
Guesses written before running:
 1. part A: on the belt, |U[9-a, n] - U[9, n]| is below 0.6 for every neuron but one at a = 2, 5, 6, and the comparators' weights
    (times |w_n|) add up to 61-62 at every age.
 2. part B: remembered value = (mix of thresholds) - h_n/k_n to 0.02 M rms at those three ages.
 3. part C: the ceiling at the maximum's own place lies below the runner-up, the ceiling at the runner-up's place above it by
    more than 0.1 of the lead; the maximum stands at its ceiling in over 90% of states at each of the three ages, the
    runner-up in under 5%.
 4. part D: neuron 3 is off mostly when the input that is 3 steps old is low (outside the top two): over 40% then, under 5% when
    it is the maximum or the runner-up.  Un-clipping it lowers that input's remembered value.
 5. neuron 15: the same for the inputs 7 and 8 steps old.
Output: juniper_47_ceilings.txt
"""
import os
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

BELT = [0, 3, 10, 11, 12, 13, 14, 15, 2]
COMP = [7, 1, 6, 8]
TAG = os.environ.get("JUNIPER_DATA", "")                     # "_seed1301" for the second sample
d = np.load(HERE / f"juniper_30_units_data{TAG}.npz")
X, H, V, TH, F = d["X"], d["H"], d["V"], d["TH"], d["F"]
n = len(X)
zero = np.zeros(n)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
out = []

# ---- A. the weights
out.append("A. what each place of age a gets from each neuron, read against the newest place:  U[9-a, n] - U[9, n]")
out.append("   age a |  belt and neuron 2: " + " ".join(f"{m:7d}" for m in BELT) + "  |  pulse 4, 5, 9          |  comparators 7, 1, 6, 8, times |w_n|, divided by beta(a)   (sum) | beta(a)")
for a in range(1, 10):
    dU = U[9 - a] - U[9]
    om = dU[COMP] * np.abs(w[COMP]) / beta[a]
    out.append(f"   {a:5d} |                     " + " ".join(f"{dU[m]:7.2f}" for m in BELT) + "  | " + " ".join(f"{dU[m]:6.2f}" for m in (4, 5, 9))
               + "  |  " + " ".join(f"{v:6.2f}" for v in om) + f"   ({om.sum():5.2f}) | {beta[a]:5.1f}")
out.append(f"   neuron 5's pulse reaches the place of age 2 through neuron 0: W[0,5] (U[7,0] - U[9,0]) = {W[0, 5] * (U[7, 0] - U[9, 0]):.2f} points per unit of the pulse;"
           f" times 18.62 (the pulse per unit of the input, juniper_17) = {18.62 * W[0, 5] * (U[7, 0] - U[9, 0]):.1f} points per unit of input (beta(2) = {beta[2]:.1f})")
out.append("   through every other neuron together: " + f"{18.62 * sum(W[m, 5] * (U[7, m] - U[9, m]) for m in range(16) if m != 0):.1f}")

# ---- B, C. the ceiling on states
MAIN = {2: 0, 5: 11, 6: 10}                                  # age of the place at the reading -> its belt neuron
rows = {a: [] for a in MAIN}
for t in range(3, 10):
    h = H[:, t]
    h1 = step(h, zero)                                       # one more input of 0
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[np.arange(n), pM], X[np.arange(n), pS]
    th = np.maximum(TH[:, t], 0)                             # thresholds for the next input (comparators 7, 1, 6, 8); below 0 = off after a 0
    for a, m in MAIN.items():
        pos = t - (a - 1)                                    # the input that is a - 1 steps old now, a steps old at the reading
        if pos < 0:
            continue
        dU = U[9 - a] - U[9]
        v = V[:, t, pos]
        mix = th @ (dU[COMP] * np.abs(w[COMP])) / beta[a]
        kn = -beta[a] / dU[m]                                # h_n per unit of remembered value
        ceil = v + h1[:, m] / kn                             # everything except the main neuron's part
        kind = np.where(pos == pM, 0, np.where(pos == pS, 1, 2))
        ok = (S > 0.2 * M) & np.isfinite(v) & np.isfinite(mix)
        rows[a].append(np.column_stack([v, mix, ceil, h1[:, m], M, S, kind, np.full(n, kn)])[ok])
out.append("\nB. at the three ages with one belt neuron: remembered value against (mix of the four thresholds) - h_n / k_n")
out.append("C. the ceiling (remembered value + h_n / k_n) by what the input is; fit ceiling = S + pi (M - S) through zero")
for a, m in MAIN.items():
    r = np.concatenate(rows[a])
    v, mix, ceil, hn, M, S, kind, kn = r.T
    lead = M - S
    out.append(f"   place of age {a} (neuron {m}, k = {kn[0]:.1f} per unit of input): rms of [remembered value - (mix - h/k)] = {np.sqrt(np.mean(((v - mix + hn / kn) / M) ** 2)):.3f} M;"
               f"  rms of [ceiling - mix] = {np.sqrt(np.mean(((ceil - mix) / M) ** 2)):.3f} M   ({len(r)} states)")
    for k, name in enumerate(("the maximum", "the runner-up", "another input")):
        g = kind == k
        pi = (lead[g] @ (ceil[g] - S[g])) / (lead[g] @ lead[g])
        out.append(f"      the input there is {name:14s}: neuron off (input at the ceiling) in {100 * np.mean(hn[g] <= 0):5.1f}%;  mean (ceiling - remembered value) = {np.mean((ceil[g] - v[g]) / M[g]):6.3f} M;"
                   f"  mean (ceiling - S) = {np.mean((ceil[g] - S[g]) / M[g]):6.3f} M;  pi = {pi:6.2f}, variance of (ceiling - S) left {np.mean((ceil[g] - S[g] - pi * lead[g]) ** 2) / np.var(ceil[g] - S[g]):.2f};"
                   f"  mean (remembered value - S) = {np.mean((v[g] - S[g]) / M[g]):6.3f} M")

# ---- D. neurons 3 and 15: floors?
out.append("\nD. neurons 3 and 15.  Share of states with the neuron off, by what the input of a given age is (maximum | runner-up | another input that was above the floor when it came | below the floor)")
for m in (3, 15):
    for a in range(1, 9):
        cnt = np.zeros((4, 2))
        for t in range(max(3, a + 1), 10):
            pos = t - a
            order = np.argsort(X[:, :t + 1], 1)
            pM, pS = order[:, -1], order[:, -2]
            M, S = X[np.arange(n), pM], X[np.arange(n), pS]
            fl = F[:, pos - 1] if pos >= 1 else np.full(n, 0.0)
            kind = np.where(pos == pM, 0, np.where(pos == pS, 1, np.where(X[:, pos] > fl, 2, 3)))
            ok = S > 0.2 * M
            off = H[:, t, m] <= 0
            for k in range(4):
                g = ok & (kind == k)
                cnt[k] += [off[g].sum(), g.sum()]
        out.append(f"   neuron {m:2d}, input {a} steps old: " + " | ".join(f"{100 * c[0] / max(c[1], 1):5.1f}%" for c in cnt))
out.append("   un-clip for one step (states where the neuron is off): mean change of the remembered value of the input that is a = 1..8 steps old, in units of M")
for m in (3, 15, 0, 11, 10):
    acc = np.zeros((9, 2))
    for t in range(3, 10):
        pre = H[:, t - 1] @ W.T + X[:, t, None] * w
        h = H[:, t]
        off = pre[:, m] < 0
        h2 = h.copy(); h2[:, m] = pre[:, m]
        s0, s2 = step(h, zero) @ U.T, step(h2, zero) @ U.T
        M = X[:, :t + 1].max(1)
        S = np.sort(X[:, :t + 1], 1)[:, -2]
        g = off & (S > 0.2 * M)
        for a in range(1, min(t + 1, 9)):
            dv = ((s2[:, 9 - (a + 1)] - s2[:, 9]) - (s0[:, 9 - (a + 1)] - s0[:, 9])) / beta[a + 1]
            acc[a] += [np.sum(dv[g] / M[g]), g.sum()]
    out.append(f"   neuron {m:2d}: " + " ".join(f"{acc[a, 0] / max(acc[a, 1], 1):7.3f}" for a in range(1, 9)))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_47_ceilings{TAG}.txt").write_text(txt + "\n", encoding="utf-8")
