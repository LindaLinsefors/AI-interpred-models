"""Runner, 2026-12-15: an attack on section 3 of report.md ("the mark travels with the input; neuron 11's ReLU cuts it").

Juniper's test compares, with neuron 11 linear at EVERY step, the network with and without neuron 0 un-clipped at t0;
the 11-linear network is a different network, so 7.5% -> 51% could come from that network's other differences.
Sharper test: change only ONE step of one neuron.  For states where neuron 0 is clipped at t0 with the maximum 2 steps
old (c > 0.3, S > 0, as in clip_effect.py, same seed), take the step s = t0 + 3 (maximum 5 steps old) and, for each
neuron k, compare at step 9:
    run A: neuron k without ReLU at step s only;
    run B: the same, and neuron 0 without ReLU at step t0.
Answers changed (B against A).  k = none is the original test (0.075 at j = 3 in clip_effect.txt).
Prediction written before running: if neuron 11's clip at step s is what cuts the mark, k = 11 alone brings the answers
changed back to about 0.5, and every other k leaves them near 0.08.  If no single neuron does it (several share the cut,
or the 11-linear network differs elsewhere), k = 11 gives much less than 0.5.
Only t0 with t0 + 3 <= 9, answers read at step 9.
First version pooled t0 = 2..6 over all k; this one is per j = 9 - t0 and a few k (pooling mixed in later cuts).
Output: ../runner_mark_cut.txt.   Run: python -B runner_mark_cut.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                # noqa: E402

N = 400_000
X = sample(N, seed=1233)


def run(unclips=()):
    h = np.zeros((N, 16)); Z = []
    for t in range(10):
        z = X[:, t, None] * w + h @ W.T
        h = np.maximum(z, 0)
        for (tt, n) in unclips:
            if tt == t:
                h[:, n] = z[:, n]
        Z.append(z)
    return (h @ U.T).argmax(1), np.stack(Z, 1)


_, Z0 = run()
out = ["N(0,1), 400,000 sequences, seed 1233 (as clip_effect.py).  Answers changed at step 9 by un-clipping neuron 0 at t0,",
       "when neuron k also has no ReLU at the single step s = t0 + 3 (in both runs).", ""]
sel_all, rows = {}, {}
for t0 in range(2, 7):
    o = np.argsort(X[:, :t0 + 1], 1)
    pM, pS = o[:, -1], o[:, -2]
    sel_all[t0] = (-Z0[:, t0, 0] > 0.3) & (t0 - pM == 2) & (X[np.arange(N), pS] > 0)
CASES = [("none", lambda t0: []), ("11 at s", lambda t0: [(t0 + 3, 11)]), ("10 at s", lambda t0: [(t0 + 3, 10)]),
         ("5 at s", lambda t0: [(t0 + 3, 5)]), ("15 at s", lambda t0: [(t0 + 3, 15)]),
         ("11 at s and 10 at s+1", lambda t0: [(t0 + 3, 11)] + ([(t0 + 4, 10)] if t0 + 4 <= 9 else [])),
         ("11 at every step", lambda t0: [(t, 11) for t in range(10)])]
out.append("   by j = 9 - t0 (j = 3: the cut step s is the last step; j = 4: neuron 10's step s + 1 is the last)")
out.append("   case                      " + " ".join(f"j={9 - t0}" for t0 in (6, 5, 4)))
for lab, f in CASES:
    vals = []
    for t0 in (6, 5, 4):
        sel = sel_all[t0]
        aA, _ = run(f(t0))
        aB, _ = run(f(t0) + [(t0, 0)])
        vals.append(np.mean((aA != aB)[sel]))
    out.append(f"   {lab:25s} " + " ".join(f"{v:.3f}" for v in vals))
txt = "\n".join(out)
print(txt)
(HERE.parent / "runner_mark_cut.txt").write_text(txt + "\n", encoding="utf-8")
