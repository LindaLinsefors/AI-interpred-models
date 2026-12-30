"""Runner, 2026-12-30 (units brainstorm, round 2). Are the neuron groups separate machines?  Cut the couplings between them.

Groups: K = core: neuron 2 (level), comparators 1, 6, 7, 8, neuron 4;  B = belt: 0, 3, 10-15;  neurons 5 and 9.
The belt feeds the core a little (0.05-0.10 M of a threshold).  An old test (report_v2, e29) cut all other neurons' weights
into the six core neurons and got 51%.  Here the cut weights are replaced by least-squares stand-ins on core neurons only.
 (1) cut belt, 5, 9 -> core;        a: nothing put back;  b: put back a multiple of neuron 2 only;  c: a fit on all six core neurons
 (2) cut single routes in the whole network, b-type stand-ins (multiple of neuron 2) or nothing:
     comparators -> belt, neuron 2 -> belt, belt -> neuron 5, belt -> neuron 9, comparators -> 5, ...
Accuracy on fresh sequences; the fit uses seed 1, the test seed 2.   Untouched: 0.953.
Output: runner_groups1.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

COMP, LEV, BELT = [1, 6, 7, 8], [2], [0, 3, 10, 11, 12, 13, 14, 15]
CORE = [1, 2, 4, 6, 7, 8]
Xf, Xt = sample(60_000, seed=1), sample(200_000, seed=2)
y = np.argsort(Xt, 1)[:, -2]


def states(X, W):
    h = np.zeros((len(X), 16)); H = []
    for t in range(10):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0); H.append(h)
    return H


Hf = np.concatenate(states(Xf, W)[:9])                                   # all states that a next step reads


def cut(routes, basis=None):
    """Remove W[to, frm] for each (to, frm); basis: core neurons whose multiples stand in for the removed input (fit per target)."""
    W2 = W.copy()
    for to, frm in routes:
        for n in to:
            f = [k for k in frm if k != n]
            y0 = Hf[:, f] @ W[n, f]
            W2[n, f] = 0
            if basis is not None:
                b = [k for k in basis if k not in f]
                co = np.linalg.lstsq(Hf[:, b], y0, rcond=None)[0]
                W2[n, b] += co
    return W2


def acc(W2):
    h = states(Xt, W2)[9]
    return np.mean((h @ U.T).argmax(1) == y)


out = [f"accuracy, untouched: {acc(W):.3f}", "", "(1) the core (2, 4, 1, 6, 7, 8) made to run on its own: belt and neurons 5, 9 -> core cut"]
R1 = [(CORE, BELT + [5, 9])]
out.append(f"   nothing put back                                    {acc(cut(R1)):.3f}")
out.append(f"   a multiple of neuron 2 put back (6 numbers)         {acc(cut(R1, [2])):.3f}")
out.append(f"   multiples of neurons 2 and 4 (12 numbers)           {acc(cut(R1, [2, 4])):.3f}")
out.append(f"   a fit on all six core neurons (36 numbers)          {acc(cut(R1, CORE)):.3f}")
for lab, r in (("only belt -> comparators", [(COMP, BELT)]), ("only belt -> neuron 4", [([4], BELT)]), ("only belt -> neuron 2", [([2], BELT)]),
               ("only 5, 9 -> core", [(CORE, [5, 9])])):
    out.append(f"      {lab:30s} nothing {acc(cut(r)):.3f};  multiple of 2: {acc(cut(r, [2])):.3f};  six core: {acc(cut(r, CORE)):.3f}")
out += ["", "(2) other routes: nothing put back | multiple of neuron 2 | multiples of the six core neurons"]
for lab, r in (("comparators -> belt", [(BELT, COMP)]), ("neuron 2 -> belt", [(BELT, LEV)]), ("belt -> neuron 5", [([5], BELT)]), ("comparators -> neuron 5", [([5], COMP)]),
               ("belt -> neuron 9", [([9], BELT)]), ("comparators -> neuron 9", [([9], COMP)]), ("neuron 4 -> belt", [(BELT, [4])]), ("neuron 5 -> belt", [(BELT, [5])]),
               ("neuron 9 -> belt", [(BELT, [9])]), ("neuron 4 -> comparators", [(COMP, [4])]), ("comparators -> comparators", [(COMP, COMP)]),
               ("belt -> belt", [(BELT, BELT)])):
    out.append(f"   {lab:30s} {acc(cut(r)):.3f} | {acc(cut(r, [2])):.3f} | {acc(cut(r, CORE)):.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_groups1.txt").write_text(txt + "\n", encoding="utf-8")
