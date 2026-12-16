"""Juniper, 2026-12-15. Neuron 15 un-clipped at one step t0: which input does the network then name, and which did it lose?

clip_effect.txt: per unit of clipped amount c, un-clipping neuron 15 at t0 changes the score of the input that was d steps
old at t0 by -2.6 (d = 7, at once; -2.0 and -2.2 one and two steps later) and by +0.7 to +1.2 (d = 2, two to four steps
later); the other entries move by less than 0.6.  Which of the two costs the answers?

PREDICTION, written before the first run (2026-12-15 15:28): among the answers that change, the newly named input was
2 steps old at t0 in more than 40% (if it were any earlier input at random: about 15%), and the true runner-up was 6 or 7
steps old at t0 in less than 20%.

Output: ../neuron15_changed.txt.   Run: python -B neuron15_changed.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                               # noqa: E402

N = 600_000
X = sample(N, seed=1235)
n = 15
h = np.zeros((N, 16)); Hs, Zs = [], []
for t in range(10):
    z = X[:, t, None] * w + h @ W.T
    h = np.maximum(z, 0); Hs.append(h); Zs.append(z)
ans0 = (h @ U.T).argmax(1)
o = np.argsort(X, 1); pM, pS, pT = o[:, -1], o[:, -2], o[:, -3]
right0 = ans0 == pS
out = [f"N(0,1), {N} sequences, seed 1235.  Neuron 15's ReLU removed at one step t0, in states where it is clipped by more than 0.3.",
       "Only sequences the untouched network gets right.  d = age at t0 (t0 - position); negative d = the input arrived after t0.", ""]
D = np.arange(-4, 10)
wrong_d = np.zeros(len(D)); true_d = np.zeros(len(D)); base_d = np.zeros(len(D))
tot = 0; totsel = 0; kind = np.zeros(3); joint = {}
for t0 in range(2, 9):
    c = -Zs[t0][:, n]
    sel = (c > 0.3) & right0
    h = Hs[t0].copy(); h[:, n] = Zs[t0][:, n]
    for t in range(t0 + 1, 10):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    a1 = (h @ U.T).argmax(1)
    ch = sel & (a1 != ans0)
    tot += ch.sum(); totsel += sel.sum()
    dw = t0 - a1[ch]; dt = t0 - pS[ch]
    for i, d in enumerate(D):
        wrong_d[i] += (dw == d).sum(); true_d[i] += (dt == d).sum(); base_d[i] += (t0 - pS[sel] == d).sum()
    kind += [(a1[ch] == pM[ch]).sum(), (a1[ch] == pT[ch]).sum(), ((a1[ch] != pM[ch]) & (a1[ch] != pT[ch])).sum()]
    for a, b in zip(dw, dt):
        joint[(a, b)] = joint.get((a, b), 0) + 1
out.append(f"states: {totsel}; answers changed: {tot} ({tot / totsel:.3f}); the new answer is the maximum {kind[0] / tot:.2f}, the third {kind[1] / tot:.2f}, another input {kind[2] / tot:.2f}")
out.append("")
out.append("    d    newly named input   true runner-up (changed answers)   true runner-up (all selected states)")
for i, d in enumerate(D):
    out.append(f"   {d:+d}        {wrong_d[i] / tot:.3f}               {true_d[i] / tot:.3f}                          {base_d[i] / totsel:.3f}")
out.append("")
out.append("most common pairs (d of the newly named input, d of the true runner-up): share of changed answers")
for (a, b), v in sorted(joint.items(), key=lambda kv: -kv[1])[:12]:
    out.append(f"   ({a:+d}, {b:+d}): {v / tot:.3f}")
(HERE.parent / "neuron15_changed.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
