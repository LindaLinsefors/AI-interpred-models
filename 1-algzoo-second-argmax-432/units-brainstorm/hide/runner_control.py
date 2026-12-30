"""Runner, 2026-12-30 (units brainstorm). Control for 'one cell per past input'.

Any starting pattern v gives a basis v, A v, A^2 v, ... in which the resting map only shifts, so 'it shifts' proves nothing.
What could have been otherwise: that ONE entry of the scores follows the pattern along.  Measure for a pattern:
   own share = mean over k = 1..8 of  s_k[entry d + k]^2 / sum over entries of s_k^2   (s_k = scores of A^(k-1) v, mean removed),
   with the best offset d in 0..2 chosen for each pattern, and the size of the followed entry over k (last / first).
Compared: neuron 5's pattern, neuron 4's, neuron 9's, the four comparators', and 20,000 random patterns (isotropic in the 13
neurons; and random mixtures of the eight register dimensions only).
Also: the runner coordinate as the total of the cells (identity), with the weights each cell gets.
Output: runner_control.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, B, LEFT, P_R, SLOT, U, W, o, w               # noqa: E402

Us = U[::-1][:, o]
Ak = [np.eye(13)]
for _ in range(8):
    Ak.append(A @ Ak[-1])
RD = np.stack([Us @ Ak[k] for k in range(8)])                              # (k, age, 13)


def own(V):
    """V: (n, 13).  Returns best own share, its offset, ratio last/first of the followed entry."""
    s = np.einsum("kan,vn->vka", RD, V); s = s - s.mean(2, keepdims=True)
    tot = (s ** 2).sum(2)
    best = np.zeros(len(V)); off = np.zeros(len(V), int); ratio = np.zeros(len(V))
    for d in range(3):
        ks = [k for k in range(8) if d + k <= 9]
        ent = np.stack([s[:, k, d + k] for k in ks], 1)
        sh = (ent ** 2 / tot[:, ks]).mean(1)
        b = sh > best
        best[b], off[b], ratio[b] = sh[b], d, (ent[:, -1] / ent[:, 0])[b]
    return best, off, ratio


out = ["own share of the score pattern on the one entry that moves along (1 = perfectly one entry; 0.1 = no entry stands out)"]
for lab, v in [("neuron 5", W[o, 5]), ("neuron 4", W[o, 4]), ("neuron 9", W[o, 9])] + [(f"comparator {n}", (o == n) * 1.0) for n in (1, 6, 7, 8)]:
    b, d, r = own(v[None])
    out.append(f"   {lab:14s} {b[0]:.2f}   (offset {d[0]}, followed entry last/first {r[0]:+.2f})")
rng = np.random.default_rng(0)
for lab, V in [("random, 13 neurons", rng.standard_normal((20000, 13))), ("random, register only", rng.standard_normal((20000, 13)) @ P_R.T)]:
    b, d, r = own(V)
    out.append(f"   {lab:22s} median {np.median(b):.2f}, 99th percentile {np.quantile(b, .99):.2f}, largest {b.max():.2f}")
ell = LEFT["runner"].real
out += ["", "runner coordinate of one unit in each cell (ages 2..9): " + " ".join(f"{ell @ B[:, j]:.2f}" for j in range(8)),
        "   so  runner coordinate = sum over cells of these weights times the cell's content (exact identity; largest error "
        f"{np.abs(ell - (ell @ B) @ SLOT).max():.1e})"]
txt = "\n".join(out)
print(txt)
(HERE / "runner_control.txt").write_text(txt + "\n", encoding="utf-8")
