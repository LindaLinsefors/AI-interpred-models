"""Juniper, 2026-12-30 (units brainstorm).  The level-runner plane in the readers' own basis, weights only.

top   = what neuron 4's threshold reads of the plane;  floor = what neuron 5's level reads of it (both in input units).
1. One step of the resting map on the plane, written in (top, floor): is each of them carried by itself?
   For comparison the same in the eigen-basis is diag(1.0099, 0.9735) by definition.
2. Runner's claim (14:51): level pattern = alpha c + beta b, runner pattern = gamma c - delta b with c on comparators +
   neuron 2 and b on the belt.  Recomputed here with c, b taken as the level pattern's own two halves, and with the
   blocks' own slow patterns; and the 2 x 2 map in the amounts of c and b.
Guess written before running: in (top, floor) the top's own factor is within 0.01 of 1 and the cross terms are below 0.02.
Output: juniper_23_plane_map.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, W, w
import modes as md

ORD = md.ORD
A = W[np.ix_(ORD, ORD)]
CORE, BELT = [1, 6, 7, 8, 2], [0, 3, 10, 11, 12, 13, 14, 15]
iC, iB = [ORD.index(k) for k in CORE], [ORD.index(k) for k in BELT]
rL, rR = md.RIGHT["level"].real, md.RIGHT["runner"].real
lam = np.diag([md.LAM["level"].real, md.LAM["runner"].real])
out = []
P = out.append

top = -W[4, ORD] / w[4]
floor = -(W[5, ORD] @ A) / (W[5, ORD] @ w[ORD])
R = np.array([[top @ rL, top @ rR], [floor @ rL, floor @ rR]])       # (top, floor) = R (zeta_level, zeta_runner)
Mtf = R @ lam @ np.linalg.inv(R)
P("1. One resting step on the plane, in the readers' basis (input units):")
P(f"   top'   = {Mtf[0, 0]:+.4f} top {Mtf[0, 1]:+.4f} floor")
P(f"   floor' = {Mtf[1, 0]:+.4f} top {Mtf[1, 1]:+.4f} floor")
for ratio in (0.3, 0.5, 0.7, 0.85):
    P(f"   with floor = {ratio} top: top changes by {100 * (Mtf[0, 0] + Mtf[0, 1] * ratio - 1):+.2f}% per step, floor by {100 * (Mtf[1, 0] / ratio + Mtf[1, 1] - 1):+.2f}%")
Ri = np.linalg.inv(R)
P(f"   level coordinate = {Ri[0, 0]:+.2f} top {Ri[0, 1]:+.2f} floor;  runner coordinate = {Ri[1, 0]:+.2f} top {Ri[1, 1]:+.2f} floor   (in the modes' own scales)")
P(f"   floor without the top: zero of the level coordinate is at floor = {-Ri[0, 0] / Ri[0, 1]:.2f} top; zero of the runner coordinate at floor = {-Ri[1, 0] / Ri[1, 1]:.2f} top")

cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
lam_c, V_c = np.linalg.eig(W[np.ix_(CORE, CORE)])
lam_s, V_s = np.linalg.eig(W[np.ix_(BELT, BELT)])
cb = np.real(V_c[:, np.argmin(np.abs(lam_c - 0.959))])
bb = np.real(V_s[:, np.argmin(np.abs(lam_s - 1.025))])
P("")
P("2. The two patterns, half by half (cosines):")
P(f"   on comparators + neuron 2: level half vs runner half {cos(rL[iC], rR[iC]):+.3f}; level half vs the block's own slow pattern {cos(rL[iC], cb):+.3f}; runner half vs it {cos(rR[iC], cb):+.3f}")
P(f"   on the belt:               level half vs runner half {cos(rL[iB], rR[iB]):+.3f}; level half vs the block's own slow pattern {cos(rL[iB], bb):+.3f}; runner half vs it {cos(rR[iB], bb):+.3f}")
for name, c, b in (("c, b = the level pattern's own halves", rL[iC] / np.linalg.norm(rL[iC]), rL[iB] / np.linalg.norm(rL[iB])),
                   ("c, b = the blocks' own slow patterns", cb / np.linalg.norm(cb) * np.sign(cb @ rL[iC]), bb / np.linalg.norm(bb) * np.sign(bb @ rL[iB]))):
    V = np.array([[c @ rL[iC], c @ rR[iC]], [b @ rL[iB], b @ rR[iB]]])          # amounts of (c, b) in each pattern
    miss = [np.sqrt(1 - (V[0, k] ** 2 + V[1, k] ** 2) / (r @ r)) for k, r in enumerate((rL, rR))]
    Mcb = V @ lam @ np.linalg.inv(V)
    P(f"   {name}: level = {V[0, 0]:+.3f} c {V[1, 0]:+.3f} b, runner = {V[0, 1]:+.3f} c {V[1, 1]:+.3f} b; share of length missed {miss[0]:.2f}, {miss[1]:.2f}")
    P(f"      one resting step in the amounts: c' = {Mcb[0, 0]:+.4f} c {Mcb[0, 1]:+.4f} b;  b' = {Mcb[1, 0]:+.4f} c {Mcb[1, 1]:+.4f} b")
    Vi = np.linalg.inv(V)
    rd = lambda v: np.array([v @ rL, v @ rR]) @ Vi                             # a reader's weights on the amounts of c and b
    P("      readers' weights on (c, b), each scaled to its weight on c: " + "; ".join(
        f"{nm} 1 : {rd(v)[1] / rd(v)[0]:+.2f}" for nm, v in (("thr 4", top), ("thr 7", -W[7, ORD] / w[7]), ("thr 6", -W[6, ORD] / w[6]), ("thr 8", -W[8, ORD] / w[8]),
                                                           ("thr 1", -W[1, ORD] / w[1]), ("floor", floor))))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_23_plane_map.txt").write_text(txt + "\n", encoding="utf-8")
