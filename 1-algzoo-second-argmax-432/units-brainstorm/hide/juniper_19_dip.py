"""Juniper, 2026-12-30 (units brainstorm). Independent recomputation of Runner's test of the dip in neuron 2, and one
more arm.  Written from the description (units.md section 5, round2_runner.md 6b) without opening runner_dip.py;
I have seen its printed output.

Neuron 2 holds about c M, M = the largest input up to one step ago, but sags when the maximum is 5-8 steps old.
Arms: the four comparators (rows 1, 6, 7, 8 of W) read, in place of neuron 2's real value,
  exact      c M+                                  (no dip)                       [Runner: accuracy 0.953 -> 0.878]
  lead dip   c S+ + (M - S+) n2_lone(age of M)     (the dip of a lone maximum, scaled by the lead M - S)
  full dip   M n2_lone(age of M)                   (the dip of a lone maximum, scaled by M itself)
where n2_lone(a) is neuron 2's own value a steps after a lone maximum of 1, M and S are the top two of the inputs
neuron 2 has seen (up to x_(t-2) when x_t is read), and c = n2_lone(1).  Everything else in the network is untouched,
neuron 2 itself included.  A fourth arm gives neuron 4 the exact value too.
Guesses before running: 'exact' reproduces Runner's 0.88 and the collapse when the runner-up arrives 7-9 steps after
the maximum; 'lead dip' brings accuracy back to within 0.01 of the network; 'full dip' is clearly worse than 'lead dip'
(below 0.93).  If 'lead dip' does not restore accuracy, the dip is not simply the lone maximum's wave times the lead.
Output: juniper_19_dip.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, sample, step, w

n = 100_000
X = sample(n, seed=1248)
truth = np.argsort(X, 1)[:, -2]

# neuron 2 after a lone maximum
xl = np.zeros(10); xl[0] = 1
hl = np.zeros((1, 16)); lone = []
for t in range(10):
    hl = step(hl, xl[[t]])
    lone.append(hl[0, 2])
lone = np.array(lone)                       # lone[a] = neuron 2, a steps after the maximum's own step
c = lone[1]


def run(arm, rows):
    h = np.zeros((n, 16))
    for t in range(10):
        pre = h @ W.T + X[:, t, None] * w
        if arm != "network" and t >= 2:
            seen = X[:, :t - 1]                                   # x_0 .. x_(t-2): what neuron 2 holds in h_(t-1)
            order = np.argsort(-seen, 1)
            M = np.maximum(np.take_along_axis(seen, order[:, :1], 1)[:, 0], 0)
            S = np.maximum(np.take_along_axis(seen, order[:, 1:2], 1)[:, 0], 0) if t >= 3 else np.zeros(n)
            age = (t - 1) - order[:, 0]                           # age of that maximum in the state h_(t-1)
            prof = lone[np.clip(age, 0, 9)]
            if arm == "exact":
                v = c * M
            elif arm == "lead dip":
                v = c * S + (M - S) * prof
            elif arm == "full dip":
                v = M * prof
            for r in rows:
                pre[:, r] += W[r, 2] * (v - h[:, 2])
        h = np.maximum(pre, 0)
    return (h @ U.T).argmax(1)


order = np.argsort(-X, 1)
pM, pS = order[:, 0], order[:, 1]
dist = np.abs(pM - pS)
second = pS > pM                                                   # the runner-up arrived after the maximum
bins = [(1, 2), (3, 4), (5, 6), (7, 9)]
out = []
P = out.append
P(f"{n} N(0,1) sequences. c = neuron 2 one step after a lone maximum of 1 = {c:.2f}; lone profile / c: "
  + " ".join(f"{v / c:.2f}" for v in lone[1:]))
P("accuracy: all | runner-up came second, by its distance to the maximum 1-2, 3-4, 5-6, 7-9 | maximum came second, same bins")
for name, arm, rows in (("network", "network", []),
                        ("comparators read exact c M", "exact", [1, 6, 7, 8]),
                        ("comparators read the lead dip", "lead dip", [1, 6, 7, 8]),
                        ("comparators read the full dip", "full dip", [1, 6, 7, 8]),
                        ("comparators and neuron 4 read exact c M", "exact", [1, 6, 7, 8, 4]),
                        ("comparators and neuron 4 read the lead dip", "lead dip", [1, 6, 7, 8, 4]),
                        ("every neuron reads the lead dip for neuron 2", "lead dip", list(range(16)))):
    ans = run(arm, rows)
    okk = ans == truth
    a = " ".join(f"{okk[second & (dist >= lo) & (dist <= hi)].mean():.3f}" for lo, hi in bins)
    b = " ".join(f"{okk[~second & (dist >= lo) & (dist <= hi)].mean():.3f}" for lo, hi in bins)
    P(f"   {name:46s} {okk.mean():.3f} | {a} | {b}")

# how well does the lead dip describe neuron 2 itself?
h = np.zeros((n, 16)); num = den = 0.0; num2 = 0.0
for t in range(10):
    if t >= 3:
        seen = X[:, :t - 1]
        od = np.argsort(-seen, 1)
        M = np.maximum(np.take_along_axis(seen, od[:, :1], 1)[:, 0], 0)
        S = np.maximum(np.take_along_axis(seen, od[:, 1:2], 1)[:, 0], 0)
        prof = lone[np.clip((t - 1) - od[:, 0], 0, 9)]
        k = M > 0
        num += ((h[k, 2] - (c * S[k] + (M[k] - S[k]) * prof[k])) ** 2).sum()
        num2 += ((h[k, 2] - c * M[k]) ** 2).sum()
        den += ((h[k, 2] - h[k, 2].mean()) ** 2).sum()
    h = step(h, X[:, t])
P(f"neuron 2 itself (states with a positive maximum seen): variance left by c M: {num2 / den:.3f}; by the lead dip: {num / den:.3f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_19_dip.txt").write_text(txt + "\n", encoding="utf-8")
