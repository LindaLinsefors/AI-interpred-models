"""Runner, 2026-12-15. research_ideas.md item 7: does neuron 9 fire because comparators 7 and 8 are off, or because a
new maximum arrived (neuron 4 fired)?  Two descriptions of one event; this looks at the states where they disagree.

Neuron 9's pre-activation at step t is exactly  -0.23 x_t + sum_m W[9,m] h_(t-1)[m]  (weights: -5.03 on neuron 7,
-1.09 on 8, -0.55 on 9 itself, -0.36 on 1, +0.15 on neuron 4, the rest |W| <= 0.11).  Cells at step t-1:
    A = comparators 7 and 8 both off (h7 = h8 = 0),  B = neuron 4 fired (h4 > 0).
For each cell: share of steps where neuron 9 fires at t, the mean of each term of its pre-activation, and two exact
counterfactuals on the pre-activation alone: "would it fire with h7, h8 set to 0" and "with h4 set to 0".
Then the functional side: in each cell, set h_t[9] = 0 at that one step and count answers changed at step 9.

PREDICTIONS, written before running:
  P1. A and B: fires in > 95%.  A and not B is rare (< 1% of steps) because theta_7 ~ theta_4 (threshold4_vs_7.txt),
      and there neuron 9 fires in under half: without neuron 4's +0.15 h4 the rest is too small.
  P2. B and not A (neuron 4 fired but 7 or 8 stayed on, the false-firing region at large maximum age): fires in
      < 20%, because -5.03 h7 dominates.
  P3. So the better one-line description is "comparators 7 AND neuron 4": h7 = 0 is necessary, h4 > 0 nearly so.
  P4. Un-firing neuron 9 changes answers mostly in A and B (> 1%), little elsewhere.
Output: neuron9_description.txt (beside this script).   Run: python -B neuron9_description.py   (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, sample, w                          # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT                  # noqa: E402

N = 400_000
X = sample(N, seed=1240)


def run(kill=None):
    """Forward pass; kill = (t, mask): set h_t[9] = 0 for the masked sequences at step t."""
    h = np.zeros((N, 16)); Hs = []
    for t in range(10):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
        if kill is not None and kill[0] == t:
            h[kill[1], 9] = 0
        Hs.append(h)
    return np.stack(Hs, 1)


H = run()
ans0 = (H[:, 9] @ U.T).argmax(1)
ORDa = np.array(ORD)


def mode_piece(hp, k):
    """Neuron 9's read of mode k's part of the non-pulse state hp (n, 13)."""
    z = hp @ LEFT[k]
    part = (2 if IS_COMPLEX[k] else 1) * np.real(z[:, None] * RIGHT[k][None, :])
    return part @ W[9, ORDa]


rows = {c: {"n": 0, "fire": 0, "f_no78": 0, "f_no4": 0, "terms": np.zeros(5), "modes": np.zeros(len(NAMES)),
            "changed": 0} for c in ("A&B", "A&~B", "~A&B", "~A&~B")}
cells = lambda hp: {"A&B": (hp[:, 7] == 0) & (hp[:, 8] == 0) & (hp[:, 4] > 0),
                    "A&~B": (hp[:, 7] == 0) & (hp[:, 8] == 0) & (hp[:, 4] == 0),
                    "~A&B": ~((hp[:, 7] == 0) & (hp[:, 8] == 0)) & (hp[:, 4] > 0),
                    "~A&~B": ~((hp[:, 7] == 0) & (hp[:, 8] == 0)) & (hp[:, 4] == 0)}
for t in range(1, 10):
    hp = H[:, t - 1]
    pre = X[:, t] * w[9] + hp @ W[9]
    t78 = hp[:, 7] * W[9, 7] + hp[:, 8] * W[9, 8]
    t4 = hp[:, 4] * W[9, 4]
    t9 = hp[:, 9] * W[9, 9]
    tx = X[:, t] * w[9]
    rest = pre - t78 - t4 - t9 - tx
    fires = pre > 0
    Hk = run(kill=(t, fires))                      # every firing at step t removed; counted per cell below
    changed = (Hk[:, 9] @ U.T).argmax(1) != ans0
    for c, m in cells(hp).items():
        r = rows[c]
        r["n"] += m.sum(); r["fire"] += (fires & m).sum()
        r["f_no78"] += ((pre - t78 > 0) & m).sum(); r["f_no4"] += ((pre - t4 > 0) & m).sum()
        r["terms"] += np.array([t78[m].sum(), t4[m].sum(), t9[m].sum(), tx[m].sum(), rest[m].sum()])
        r["modes"] += np.array([mode_piece(hp[m][:, ORDa], k).sum() for k in NAMES])
        r["changed"] += (changed & fires & m).sum()

steps = 9 * N
out = [f"N(0,1), {N:,} sequences, seed 1240, steps t = 1..9.  Cells at step t-1: A = comparators 7, 8 both off, "
       "B = neuron 4 fired.", "",
       "cell     share of steps  neuron 9 fires   would fire with h7=h8=0   would fire with h4=0   answers changed by "
       "removing the firing (share of the cell's steps)"]
for c, r in rows.items():
    n = max(r["n"], 1)
    out.append(f"{c:7s}  {r['n'] / steps:12.4f}   {r['fire'] / n:13.3f}   {r['f_no78'] / n:21.3f}   "
               f"{r['f_no4'] / n:19.3f}   {r['changed'] / n:.4f}")
out += ["", "mean terms of neuron 9's pre-activation per cell (neuron basis): comparators 7+8, neuron 4, neuron 9 itself, "
        "input -0.23 x_t, all other neurons"]
for c, r in rows.items():
    out.append(f"{c:7s}  " + "  ".join(f"{v / max(r['n'], 1):+7.3f}" for v in r["terms"]))
out += ["", "the 'all other neurons' + comparators 7+8 part split by mode instead (non-pulse neurons only): "
        + ", ".join(NAMES)]
for c, r in rows.items():
    out.append(f"{c:7s}  " + "  ".join(f"{v / max(r['n'], 1):+7.3f}" for v in r["modes"]))
txt = "\n".join(out)
print(txt)
(HERE / "neuron9_description.txt").write_text(txt + "\n", encoding="utf-8")
