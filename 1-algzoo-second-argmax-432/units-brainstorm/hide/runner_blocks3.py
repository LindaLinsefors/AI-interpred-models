"""Runner, 2026-12-30 (units brainstorm, round 2). Which neuron group does each mode live in?  Weights only.

(1) Participation of a mode in a group = sum over the group's neurons of (left vector x right vector); adds up to 1 over the 13
    neurons and does not depend on the normalisation.  Predicted before running: clock, echo, transient in the comparators;
    level in neuron 2; runner, short clock, h2, h3, alternating in the belt; each above 0.6.
(2) Turn the couplings between the groups on from 0 to 1 and follow the eigenvalues.
(3) Control: the same score (sum over the 13 modes of the participation in the group assigned to it) for all ways to pick a
    group of 4, 1 and 8 with the best assignment of modes: is 1,6,7,8 | 2 | rest the best cut?
Output: runner_blocks3.txt
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, W                                               # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT                         # noqa: E402

o = list(ORD); C, L, B = [1, 6, 7, 8], [2], [0, 3, 10, 11, 12, 13, 14, 15]
part = {k: (2 if IS_COMPLEX[k] else 1) * np.real(LEFT[k] * RIGHT[k]) for k in NAMES}   # sums to 1 (real) or 2 (pair)
idx = lambda g: [o.index(n) for n in g]
out = ["(1) participation (share of the mode; pairs divided by 2): comparators | neuron 2 | belt"]
for k in NAMES:
    v = part[k] / part[k].sum()
    out.append(f"   {k:7s} {v[idx(C)].sum():+.2f} | {v[idx(L)].sum():+.2f} | {v[idx(B)].sum():+.2f}")
A = W[np.ix_(o, o)]; mask = np.zeros((13, 13))
for g in (C, L, B):
    mask[np.ix_(idx(g), idx(g))] = 1
out += ["", "(2) eigenvalues (length @ angle) as the couplings between the groups go from 0 to 1"]
for s in (0, .25, .5, .75, 1):
    l = np.linalg.eigvals(A * (mask + s * (1 - mask))); l = l[l.imag >= -1e-9]; l = l[np.argsort(-abs(l))]
    out.append(f"   {s:.2f}: " + "  ".join(f"{abs(z):.3f}@{np.degrees(np.angle(z)):.0f}" for z in l))
P = np.stack([part[k] for k in NAMES]); dim = np.array([2 if IS_COMPLEX[k] else 1 for k in NAMES])
# assign modes to groups so that the dimensions match (4, 1, 8) and the total participation is largest
assign = []
for a in range(3 ** 9):
    z = [(a // 3 ** i) % 3 for i in range(9)]
    if [sum(d for d, x in zip(dim, z) if x == g) for g in range(3)] == [4, 1, 8]:
        assign.append(z)
assign = np.array(assign)


def score(c4, l1):
    b8 = [i for i in range(13) if i not in c4 and i != l1]
    Q = np.stack([P[:, list(c4)].sum(1), P[:, l1], P[:, b8].sum(1)], 1)   # (9 modes, 3 groups)
    s = Q[np.arange(9), assign].sum(1)
    return s.max(), assign[s.argmax()]


allc = []
for c4 in combinations(range(13), 4):
    for l1 in range(13):
        if l1 not in c4:
            s, z = score(c4, l1); allc.append((s, [o[i] for i in c4], o[l1], z))
allc.sort(key=lambda t: -t[0])
mine = score(tuple(idx(C)), o.index(2))
out += ["", f"(3) total participation in the assigned group (of 13): this cut {mine[0]:.2f}, modes -> group {dict(zip(NAMES, ['CLB'[x] for x in mine[1]]))}",
        f"    rank among {len(allc)} cuts into 4 + 1 + 8: {1 + sum(t[0] > mine[0] + 1e-9 for t in allc)}; best five:"]
for t in allc[:5]:
    out.append(f"      {t[0]:.2f}  comparators' place {t[1]}, level's place {t[2]}  {dict(zip(NAMES, ['CLB'[x] for x in t[3]]))}")
out.append(f"    median cut {np.median([t[0] for t in allc]):.2f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_blocks3.txt").write_text(txt + "\n", encoding="utf-8")
