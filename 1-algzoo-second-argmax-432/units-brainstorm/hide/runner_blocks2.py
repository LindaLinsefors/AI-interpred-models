"""Runner, 2026-12-30 (units brainstorm, round 2). 16 = 4 + 1 + 8 + 3?   comparators | neuron 2 | eight ring neurons | pulses.

(1) Eigenvalues of each group's own block; controls: leave out any other wave neuron instead of neuron 2; random groups of 4 and 8.
(2) Is the 8-neuron block a shift?  Find the pattern v (from neuron 5's write into the eight) and check: eight steps bring it
    back (ring), and the scores' own entry follows.  Score readout of the eight neurons: does the shift move entries by one?
    Sigma = U_R A_RR U_R^+ on ages 1..9: weight on the next age against all other weights.
(3) Couplings between the groups in natural quiet states: rms size of what each group sends to each group (as the change of
    the receiver's input), and what neuron 2 receives.
Output: runner_blocks2.txt
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

C, L, RG, PU = [1, 6, 7, 8], [2], [0, 3, 10, 11, 12, 13, 14, 15], [4, 5, 9]
V = sorted(L + RG); Us = U[::-1]
np.set_printoptions(precision=2, suppress=True, linewidth=220)


def ev(idx):
    l = np.linalg.eigvals(W[np.ix_(idx, idx)]); return l[np.argsort(-abs(l))]


def fmt(l):
    l = l[l.imag >= -1e-9]
    return "  ".join(f"{abs(z):.3f}@{np.degrees(np.angle(z)):.0f}" for z in l)


out = ["(1) eigenvalues of each group's own block (length @ angle)", f"   comparators 1,6,7,8            {fmt(ev(C))}", f"   neuron 2 alone                 {W[2, 2]:.3f}",
       f"   eight ring neurons             {fmt(ev(RG))}", f"   (a ring of 8 would have        1@0  1@45  1@90  1@135  1@180)", "   controls: the nine wave neurons without neuron ..."]
for k in RG:
    out.append(f"      without {k:2d}:                {fmt(ev([v for v in V if v != k]))}")
ring = lambda l: np.mean(np.abs(np.sort_complex(np.round(l, 9))))         # mean length of the eigenvalues
o13 = sorted(C + V)
all8 = [(np.abs(ev(list(s))).min(), s) for s in combinations(o13, 8)]
m0 = np.abs(ev(RG)).min(); rk = sum(a > m0 for a, _ in all8)
out.append(f"   smallest eigenvalue length of the eight: {m0:.3f}; among all {len(all8)} groups of eight non-pulse neurons {rk} have a larger one; best {max(all8)[0]:.3f} {max(all8)[1]}")
all4 = sorted([(np.sort(np.abs(ev(list(s))))[1], s) for s in combinations(o13, 4)])[:4]
out.append("   groups of four whose two smallest eigenvalues are smallest (forget two directions at once): " + "; ".join(f"{s} {a:.3f}" for a, s in all4))

A = W[np.ix_(RG, RG)]; UR = Us[:, RG]
for ages in (range(1, 10), range(2, 10)):
    ages = list(ages); G = UR[ages] - UR[ages].mean(0)
    Sg = G @ A @ np.linalg.pinv(G)
    nxt = [Sg[i + 1, i] for i in range(len(ages) - 1)]
    oth = Sg.copy()
    for i in range(len(ages) - 1):
        oth[i + 1, i] = np.nan
    out.append(f"(2) ring neurons only, scores of ages {ages[0]}..{ages[-1]} -> next step: weight age a -> a+1: {np.round(nxt, 2)};  all other weights: rms {np.sqrt(np.nanmean(oth ** 2)):.2f}, "
               f"last column (age {ages[-1]} -> ?): {np.round(Sg[:, -1], 2)}")
b = W[RG, 5]; r = []
for k in range(9):
    s = UR @ b; r.append(s - s.mean()); b = A @ b
out.append("    neuron 5's write into the eight ring neurons, per unit, scores by age 0..9 after 0, 1, 2, ... steps of the ring alone:")
for k, s in enumerate(r):
    out.append(f"      {k}: " + " ".join((f"[{x:+5.1f}]" if a == k + 2 else f" {x:+5.1f} ") for a, x in enumerate(s)))

N = 100_000
X = sample(N, seed=1308); R = np.arange(N)
od = np.argsort(-X[:, :9], 1); M, S = X[R, od[:, 0]], X[R, od[:, 1]]
q = (S > 0) & (od[:, 0] < 7) & (od[:, 1] < 7)
h = np.zeros((N, 16))
for t in range(9):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
hq = h[q] / M[q][:, None]
out += ["", f"(3) what each group sends to each group, quiet states at step 8 ({q.sum():,}), per unit of M: mean over states of the length of (mean part | varying part)",
        "      from:             comparators          neuron 2         ring"]
grp = {"comparators": C, "neuron 2": L, "ring": RG}
for to, ti in grp.items():
    line = f"      to {to:12s}"
    for fr, fi in grp.items():
        Z = hq[:, fi] @ W[np.ix_(ti, fi)].T
        line += f"   {np.linalg.norm(Z.mean(0)):6.1f} | {np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean()):5.1f}"
    out.append(line)
Z = {fr: hq[:, fi] @ W[np.ix_(C, fi)].T / -w[C] for fr, fi in grp.items()}
out += ["", "    comparators' input in units of |w_n| (their threshold / M): mean (sd) from each group"]
for fr in grp:
    out.append(f"      from {fr:12s} " + "   ".join(f"n = {c}: {m:+.2f} ({s:.2f})" for c, m, s in zip(C, Z[fr].mean(0), Z[fr].std(0))))
z4 = {fr: hq[:, fi] @ W[4, fi] / -w[4] for fr, fi in grp.items()}
out.append("    neuron 4's threshold / M: " + "   ".join(f"from {k} {v.mean():+.2f} ({v.std():.2f})" for k, v in z4.items()))
z2 = {fr: hq[:, fi] @ W[2, fi] / 17.3 for fr, fi in grp.items()}
out.append("    neuron 2's next value / 17.3 M: " + "   ".join(f"from {k} {v.mean():+.2f} ({v.std():.2f})" for k, v in z2.items()))
txt = "\n".join(out)
print(txt)
(HERE / "runner_blocks2.txt").write_text(txt + "\n", encoding="utf-8")
