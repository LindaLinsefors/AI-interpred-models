"""The lead's reference models, fitted on 2,000,000 states (seed 1) and saved to lead_models.npz for cand_lead.py.

  values3   y = a Mp+ + b S+ (S < Mp), c Mp+ (S = Mp)                                   3 parameters
  cells     y = A(aMp, aS) Mp+ + B(aMp, aS) S+ in every cell of the two ages            about 170
  harm43    per group (diag; after/before with m >= 2; after m = 0, 1; before m = 1):
            A(e) = 1, cos, sin of omega e;  B(e) = 1, cos, sin of omega e and 2 omega e;  B times 0.98^(m-2) for m >= 2
Run:  python -B lead_models.py        (about 2 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fdata import data                    # noqa: E402
from cand_lead import design_harm43, P    # noqa: E402

d = data(2_000_000, 1)
out = {}
eq = d["aS"] == d["aMp"]
out["values3"] = np.r_[np.linalg.lstsq(np.column_stack([P(d["Mp"][~eq]), P(d["S"][~eq])]), d["y"][~eq], rcond=None)[0],
                       np.linalg.lstsq(P(d["Mp"][eq])[:, None], d["y"][eq], rcond=None)[0]]
A, B = np.zeros((10, 10)), np.zeros((10, 10))
for am in range(1, 10):
    for a_s in range(10):
        g = (d["aMp"] == am) & (d["aS"] == a_s)
        if g.sum() < 50:
            continue
        cols = [P(d["Mp"][g])] + ([] if am == a_s else [P(d["S"][g])])
        c = np.linalg.lstsq(np.column_stack(cols), d["y"][g], rcond=None)[0]
        A[am, a_s], B[am, a_s] = c[0], (c[1] if am != a_s else 0.0)
out["cells_A"], out["cells_B"] = A, B
out["harm43"] = np.linalg.lstsq(design_harm43(d), d["y"], rcond=None)[0]
np.savez(HERE / "lead_models.npz", **out)
print({k: np.round(v, 3) for k, v in out.items() if k != "cells_A" and k != "cells_B"})
