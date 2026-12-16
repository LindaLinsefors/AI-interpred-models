"""Juniper, 2026-12-15. Through which neuron does a negative neuron 15 change the answer?  (open question 1 of ../report.md)

neuron15_changed.txt: with neuron 15's ReLU removed at one step t0, 5.9% of right answers change, and the newly named
input was 2 steps old at t0 in 64%.  Neuron 15's value at t0 is then -c in place of 0.  At step t0 + 1 that reaches
neuron m through the weight W[m, 15].  Here the path to ONE neuron m is cut: neuron m's pre-activation at t0 + 1 is
computed as if neuron 15 had been 0, every other neuron sees -c.  (For t0 = 9 there is no next step; t0 = 2..8.)

PREDICTION, written before running (2026-12-15 15:32): the largest weight out of neuron 15 that I have seen is
W[3, 15] = +0.81; cutting the path to neuron 3 removes more than half of the changed answers, and no other single
neuron removes more than a quarter.

Output: ../neuron15_route.txt.   Run: python -B neuron15_route.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                               # noqa: E402

N = 400_000
X = sample(N, seed=1237)
n = 15
h = np.zeros((N, 16)); Hs, Zs = [], []
for t in range(10):
    z = X[:, t, None] * w + h @ W.T
    h = np.maximum(z, 0); Hs.append(h); Zs.append(z)
ans0 = (h @ U.T).argmax(1)
pS = np.argsort(X, 1)[:, -2]
right0 = ans0 == pS
CASES = [None] + list(range(16)) + ["all"]
ch = {c: 0 for c in CASES}; two = {c: 0 for c in CASES}; tot = 0
for t0 in range(2, 9):
    c_amt = -Zs[t0][:, n]
    sel = (c_amt > 0.3) & right0
    tot += sel.sum()
    for case in CASES:
        h = Hs[t0].copy(); h[:, n] = Zs[t0][:, n]
        for t in range(t0 + 1, 10):
            z = X[:, t, None] * w + h @ W.T
            if t == t0 + 1 and case is not None:
                m = slice(None) if case == "all" else case
                z[:, m] = z[:, m] + c_amt[:, None] * W[m, n] if case == "all" else z[:, m] + c_amt * W[m, n]
            h = np.maximum(z, 0)
        a1 = (h @ U.T).argmax(1)
        d = sel & (a1 != ans0)
        ch[case] += d.sum(); two[case] += (d & (t0 - a1 == 2)).sum()
out = [f"N(0,1), {N} sequences, seed 1237.  Neuron 15 un-clipped at one step t0 = 2..8 (clipped by more than 0.3, right answers only): {tot} states.",
       "path cut at t0 + 1     weight W[m, 15]   answers changed   of which the new answer was 2 steps old at t0"]
for case in CASES:
    name = "none" if case is None else ("every neuron" if case == "all" else f"to neuron {case}")
    wt = "" if not isinstance(case, int) else f"{W[case, n]:+.2f}"
    out.append(f"   {name:16s}     {wt:>6s}           {ch[case] / tot:.4f}            {two[case] / max(ch[case], 1):.2f}")
(HERE.parent / "neuron15_route.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
