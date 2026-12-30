"""Runner, 2026-12-30 (units brainstorm, round 5). Weights only: are level/runner and clock/short clock each a sum-and-difference pair of one pattern on
the core {1, 6, 7, 8, 2} and one on the belt {0, 3, 10..15}, like the normal modes of two weakly coupled pendulums?
For a pair of modes j, k with patterns r_j, r_k (right eigenvectors): cosine between the two patterns restricted to the core, and to the belt (complex for
the clocks: size and angle); and each restricted pattern against the block's own slow / rotating eigenvector. A clean pair: size near 1 in both places and
the two angles 180 deg apart.  Control: the same numbers for pairs of modes that are not candidates.
Guess: level/runner as Juniper found (+0.98, -0.93); clock/short above 0.9 in both places, angles 180 +- 20 deg apart; the control pairs below 0.6.
Output: runner_pendulums.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import W                                                    # noqa: E402
from modes import NAMES, ORD, RIGHT                                     # noqa: E402

C, B = [1, 6, 7, 8, 2], [0, 3, 10, 11, 12, 13, 14, 15]
ic, ib = [list(ORD).index(n) for n in C], [list(ORD).index(n) for n in B]
cos = lambda u, v: np.vdot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
show = lambda z: f"{abs(z):.2f} at {np.degrees(np.angle(z)):+4.0f}"
own = {}
for nm, idx in (("core", C), ("belt", B)):
    lam, V = np.linalg.eig(W[np.ix_(idx, idx)]); own[nm] = (lam, V)
pick = lambda nm, z: own[nm][1][:, int(np.argmin(abs(own[nm][0] - z)))]
out = ["pair                 on the core        on the belt        difference of the two angles"]
for j, k in (("level", "runner"), ("clock", "short"), ("clock", "h2"), ("clock", "h3"), ("short", "h2"), ("short", "h3"), ("level", "trans"), ("runner", "trans")):
    a, b = cos(RIGHT[j][ic], RIGHT[k][ic]), cos(RIGHT[j][ib], RIGHT[k][ib])
    out.append(f"{j + ' / ' + k:18s}   {show(a):16s}   {show(b):16s}   {(np.degrees(np.angle(a) - np.angle(b))) % 360:.0f}")
out += ["", "share of the pattern's squared length on the core; |cosine| of its core part with the core's own eigenvector, of its belt part with the belt's own"]
e = lambda r, d: r * np.exp(1j * np.radians(d))
for j, zc, zb in (("level", .959, 1.025), ("runner", .959, 1.025), ("clock", e(.933, 42), e(.815, 38)), ("short", e(.933, 42), e(.815, 38))):
    r = RIGHT[j]; out.append(f"{j:8s} {np.sum(abs(r[ic]) ** 2) / np.sum(abs(r) ** 2):.2f}   core {abs(cos(pick('core', zc), r[ic])):.2f}   belt {abs(cos(pick('belt', zb), r[ib])):.2f}")
txt = "\n".join(out); print(txt); (HERE / "runner_pendulums.txt").write_text(txt + "\n", encoding="utf-8")
