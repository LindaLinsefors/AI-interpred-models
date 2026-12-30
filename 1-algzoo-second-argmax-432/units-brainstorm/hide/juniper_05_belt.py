"""Juniper, 2026-12-30 (units brainstorm). The eight satellite neurons (0, 3, 10..15) as a conveyor belt of votes.

Vote coordinates of the satellite state: v(a) = U[9 - a, SAT] . h[SAT] for the eight old ages a = 2..9
(the satellites' share of the score of the input that arrived a steps ago). 8 neurons, 8 ages, so this is a change
of basis if the 8x8 matrix G is well conditioned.

Guess before running: (1) G is invertible with a moderate condition number; (2) in vote coordinates the satellites' own
map is close to a shift 'age a -> age a+1' (entries near 1 just below the diagonal, the rest small);
(3) what the core neurons and the pulse neurons write into the satellites lands mostly at the young end (ages 2, 3).
Output: juniper_05_belt.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w   # noqa: E402

SAT = [0, 3, 10, 11, 12, 13, 14, 15]
CORE = [1, 6, 7, 8, 2]
PULSE = [4, 5, 9]
AGES = list(range(2, 10))
out = []
P = out.append
np.set_printoptions(precision=2, suppress=True, linewidth=220)

G = np.array([U[9 - a, SAT] for a in AGES])            # rows: age 2..9, columns: satellite neurons
P("G = U[9 - age, satellite]: rows age 2..9, columns neurons " + str(SAT))
for a, row in zip(AGES, G):
    P(f"   age {a}: " + " ".join(f"{v:7.2f}" for v in row))
sv = np.linalg.svd(G, compute_uv=False)
P(f"   singular values: {np.round(sv, 2)}   condition number {sv[0] / sv[-1]:.1f}")
P("")

Ass = W[np.ix_(SAT, SAT)]
S = G @ Ass @ np.linalg.inv(G)
P("the satellites' own map in vote coordinates: new vote at age (row) from old vote at age (column)")
P("             " + " ".join(f"from {a:2d}" for a in AGES))
for a, row in zip(AGES, S):
    P(f"   to age {a}: " + " ".join(f"{v:7.2f}" for v in row))
P("")
# also the votes for ages 0 and 1 that the satellites give (not coordinates, just readings)
G01 = np.array([U[9 - a, SAT] for a in (0, 1)]) @ np.linalg.inv(G)
P("the satellites' share of the votes for ages 0 and 1, as a combination of their eight vote coordinates")
for a, row in zip((0, 1), G01):
    P(f"   age {a}: " + " ".join(f"{v:7.2f}" for v in row))
P("")

P("what one unit of another neuron writes into the satellites at the next step, in vote coordinates (ages 2..9)")
P("   (for a comparator, 'one unit' is |w_n| x one unit of (threshold - input))")
P("   source        " + " ".join(f"age {a:2d}" for a in AGES))
for k in CORE + PULSE:
    scale = abs(w[k]) if k in (1, 6, 7, 8) else 1.0
    prof = G @ W[SAT, k] * scale
    P(f"   neuron {k:2d} x{scale:5.1f}: " + " ".join(f"{v:7.2f}" for v in prof))
prof = G @ W[np.ix_(SAT, [1, 6, 7, 8])] @ np.abs(w[[1, 6, 7, 8]])
P("   all four comparators together (a common shift of their thresholds, or minus the input): "
  + " ".join(f"{v:7.2f}" for v in prof))
prof = G @ w[SAT]
P("   the input directly (w on the satellites):                                               "
  + " ".join(f"{v:7.2f}" for v in prof))
P("")

# feedback: what the satellites send to the core's thresholds, in vote coordinates
P("what one unit of vote at each age sends back to the readers in the core, per step")
P("   (thresholds in input units; neuron 2 as h_2/17.3)")
Ginv = np.linalg.inv(G)
for n, nm, sc in ((7, "theta_7", 1 / abs(w[7])), (1, "theta_1", 1 / abs(w[1])), (6, "theta_6", 1 / abs(w[6])),
                  (8, "theta_8", 1 / abs(w[8])), (4, "theta_4", -1 / w[4]), (2, "h2/17.3", 1 / 17.3),
                  (5, "pre_5  ", 1.0), (9, "pre_9  ", 1.0)):
    row = W[n, SAT] @ Ginv * sc
    P(f"   {nm}: " + " ".join(f"{v:8.4f}" for v in row))

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_05_belt.txt").write_text(txt + "\n", encoding="utf-8")
