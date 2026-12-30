"""Runner, 2026-12-30 (units brainstorm, round 2). Is the dip of neuron 2 (Linda's 'the level dips') a flaw or a job?

Neuron 2 holds about 17.3 M(t-1), but sags to 0.66-0.9 of it when the maximum is 5 to 9 steps old and has been alone.
Replace neuron 2 by the exact c M(t-1)^+ (no dip), c = 17.3 times a factor g, but only for some readers:
   all readers;  neuron 4 only;  the comparators only;  the belt and neurons 5, 9 only;  the scores.
Accuracy, and by the distance e between the two arrivals of the top two (dip matters for e >= 5).
Guess before running: for neuron 4 no dip helps a little (fewer false firings); for the comparators no dip hurts at e >= 5,
because their thresholds then stay above the new runner-up and the hole is not deleted.
Output: runner_dip.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N = 100_000
X = sample(N, seed=1312); y = np.argsort(X, 1)[:, -2]; p1 = np.argsort(X, 1)[:, -1]
Mprev = np.maximum(np.maximum.accumulate(np.concatenate([np.full((N, 1), 0.0), X[:, :-1]], 1), 1), 0)   # Mprev[t] = M(t-1)^+
C = [1, 6, 7, 8]; REST = [0, 3, 10, 11, 12, 13, 14, 15, 5, 9]


def run(readers, g):
    h = np.zeros((N, 16))
    for t in range(10):
        pre = X[:, t, None] * w + h @ W.T
        if t >= 1 and len(readers):
            # neuron 2 at step t-1 holds M(t-2); its own next value is left alone, only the listed readers see the ideal one
            ideal = g * 17.3 * (Mprev[:, t - 1] if t >= 1 else 0)
            pre[:, readers] += np.outer(ideal - h[:, 2], W[readers, 2])
        h = np.maximum(pre, 0)
    return h


e = np.abs(p1 - y); came = y > p1
out = [f"{N:,} sequences, seed 1312.  accuracy: all | runner-up came second, by its distance e to the maximum 1-2, 3-4, 5-6, 7-9 | overtaken, same bins"]
bins = ((1, 2), (3, 4), (5, 6), (7, 9))


def line(lab, h):
    ok = (h @ U.T).argmax(1) == y
    r = [ok.mean()] + [ok[k & (e >= a) & (e <= b)].mean() for k in (came, ~came) for a, b in bins]
    out.append(f"   {lab:46s} {r[0]:.3f} | " + " ".join(f"{v:.3f}" for v in r[1:5]) + " | " + " ".join(f"{v:.3f}" for v in r[5:]))


line("network", run([], 1))
for g in (1.0, 1.05):
    for lab, rd in (("neuron 4 sees no dip", [4]), ("comparators see no dip", C), ("neuron 4 and comparators", [4] + C), ("belt, 5, 9 see no dip", REST)):
        line(f"{lab}, factor {g:.2f}", run(rd, g))
h = np.zeros((1, 16)); r = []
for t in range(10):
    h = np.maximum((1.0 if t == 0 else 0) * w + h @ W.T, 0)
    r.append((h[0, 2], h[0, 2] * W[2, 2], h[0, [0, 3, 10, 11, 12, 13, 14, 15]] @ W[2, [0, 3, 10, 11, 12, 13, 14, 15]], h[0, C] @ W[2, C], h[0, [4, 5, 9]] @ W[2, [4, 5, 9]]))
out += ["", "lone mark: where the dip comes from.  age: neuron 2 | next value from itself, belt, comparators, pulses"]
for t, v in enumerate(r):
    out.append(f"   {t}: {v[0]:6.2f} | {v[1]:+6.2f} {v[2]:+6.2f} {v[3]:+6.2f} {v[4]:+6.2f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_dip.txt").write_text(txt + "\n", encoding="utf-8")
