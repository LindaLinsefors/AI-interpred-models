"""Juniper, 2026-12-30 (units brainstorm). Look at the raw weights and at how often each neuron's ReLU acts.

Printed in the order comparators 1 6 7 8 | pulse 4 5 9 | others 0 2 3 10 11 12 13 14 15.
Output: juniper_01_weights.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, run, sample, w, running_stats   # noqa: E402

ORDER = [1, 6, 7, 8, 4, 5, 9, 0, 2, 3, 10, 11, 12, 13, 14, 15]
out = []
P = out.append

P("input weights w (same order)")
P("        " + " ".join(f"{n:7d}" for n in ORDER))
P("   w    " + " ".join(f"{w[n]:7.2f}" for n in ORDER))
P("")
P("W[row, col]: row = reading neuron, col = neuron read")
P("        " + " ".join(f"{n:7d}" for n in ORDER))
for r in ORDER:
    P(f"{r:5d}   " + " ".join(f"{W[r, c]:7.2f}" for c in ORDER))
P("")
P("U[position, neuron]  (position 9 = newest input at the last step)")
P("        " + " ".join(f"{n:7d}" for n in ORDER))
for p in range(10):
    P(f"{p:5d}   " + " ".join(f"{U[p, c]:7.2f}" for c in ORDER))
P("  sum   " + " ".join(f"{U[:, c].sum():7.2f}" for c in ORDER))

# how often is each neuron off, and how much is clipped
N = 200_000
X = sample(N, seed=1231)
H, Z = run(X, return_pre=True)
P("")
P(f"{N} N(0,1) sequences. Per neuron, over steps t = 2..9:")
P("neuron   off%   mean h   mean clip (-pre)+   clip>0.5 %   switches/step %")
sw = (Z[:, 2:] > 0) != (Z[:, 1:-1] > 0)
for n in ORDER:
    z = Z[:, 2:, n]
    P(f"{n:5d}  {100 * (z <= 0).mean():6.1f} {H[:, 2:, n].mean():8.2f} {np.maximum(-z, 0).mean():12.2f}"
      f" {100 * (z < -0.5).mean():12.1f} {100 * sw[:, :, n].mean():12.1f}")

# off-rate by step
P("")
P("off % by step t (rows) and neuron (columns)")
P("   t    " + " ".join(f"{n:6d}" for n in ORDER))
for t in range(10):
    P(f"{t:4d}    " + " ".join(f"{100 * (Z[:, t, n] <= 0).mean():6.1f}" for n in ORDER))

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_01_weights.txt").write_text(txt + "\n", encoding="utf-8")
