"""Runner, 2026-12-30 (units brainstorm, round 2). Comparators and wave neurons as two coupled parts (weights only + the lone mark).

(1) Eigenvalues of the comparators' own block, of the wave neurons' own block, and of the whole resting map.
(2) What feeds what, on the lone mark's pattern p_e: next step's comparators (units of |w_n|) = part from the wave neurons +
    part from the comparators themselves; next step's wave votes (scores) likewise.
(3) After the hole is deleted (comparators set to 0 once, or kept at the flat value 1 from then on): how do the wave neurons'
    votes for the mark go on?  Compare with the lone mark left alone, and with a mark written by neuron 5.
Output: runner_blocks.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

C, V = [1, 6, 7, 8], [0, 2, 3, 10, 11, 12, 13, 14, 15]
Us = U[::-1]
np.set_printoptions(precision=2, suppress=True, linewidth=200)


def eig(B):
    l = np.linalg.eigvals(B); l = l[l.imag >= -1e-9]; l = l[np.argsort(-abs(l))]
    return "  ".join(f"{abs(z):.3f}@{np.degrees(np.angle(z)):.1f}" for z in l)


o = sorted(C + V)
out = ["(1) eigenvalues (length @ angle in degrees)", f"   whole resting map     {eig(W[np.ix_(o, o)])}", f"   comparators alone     {eig(W[np.ix_(C, C)])}",
       f"   wave neurons alone    {eig(W[np.ix_(V, V)])}"]
B = W[np.ix_(C, C)] / -w[C][:, None] * -w[C][None]                        # in units of |w|
out.append(f"   comparators' block acting on equal values (1,1,1,1): {B.sum(1)}")
p = [np.maximum(w, 0)]
for _ in range(9):
    p.append(np.maximum(W @ p[-1], 0))
out += ["", "(2) lone mark, age e -> e + 1: comparators' next values / |w|: from the wave neurons | from the comparators | from pulse neurons | sum"]
for e in range(1, 9):
    h = p[e]
    f = lambda idx: W[np.ix_(C, idx)] @ h[idx] / -w[C]
    out.append(f"   e = {e}: {f(V)} | {f(C)} | {f([4, 5, 9])} | {f(V) + f(C) + f([4, 5, 9])}")
own = lambda votes, a: votes[a] - np.delete(votes, [0, a]).mean()
out += ["", "    wave neurons' votes for the mark (its entry minus the mean of the others of age >= 1), next step: from the wave neurons | from the comparators | from pulses | sum"]
for e in range(1, 9):
    h = p[e]; f = lambda idx: own(Us[:, V] @ (W[np.ix_(V, idx)] @ h[idx]), e + 1)
    out.append(f"   e = {e}: {f(V):+6.1f} | {f(C):+6.1f} | {f([4, 5, 9]):+6.1f} | {f(V) + f(C) + f([4, 5, 9]):+6.1f}")
out += ["", "(3) votes of the wave neurons for the mark j steps after its hole is deleted at age e (own entry minus mean of the others of age >= 1), ReLU kept",
        "    e   what happens                              j = 0      1      2      3      4      5"]
for e in (2, 3, 4, 5):
    for lab in ("left alone", "comparators set to 0 once", "comparators held at 1 from then on"):
        h = p[e].copy(); r = []
        for j in range(0, min(6, 10 - e)):
            if j > 0:
                h = np.maximum(W @ h, 0)
            if (j == 0 and lab != "left alone"):
                h[C] = 0
            if lab.endswith("on"):
                h[C] = -w[C]
            r.append(own(Us[:, V] @ h[V], e + j))
        out.append(f"    {e}   {lab:40s} " + " ".join(f"{x:+6.1f}" for x in r))
h = np.zeros(16); h[5] = 10.0
r = []; tot = []
base = p[3].copy(); base[C] = -w[C]                                       # a state with flat comparators, level 1
a, b = base.copy(), base.copy(); a[5] = 10.0
for j in range(1, 7):
    a, b = np.maximum(W @ a, 0), np.maximum(W @ b, 0); a[C] = b[C] = -w[C]
    d = Us[:, V] @ (a - b)[V]; r.append(own(d, j + 1))
out.append(f"        a mark written by neuron 5 (pulse 10), age 2..7:        " + " ".join(f"{x:+6.1f}" for x in r))
txt = "\n".join(out)
print(txt)
(HERE / "runner_blocks.txt").write_text(txt + "\n", encoding="utf-8")
