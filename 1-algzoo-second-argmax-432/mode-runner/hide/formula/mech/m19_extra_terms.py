"""Beyond linear-in-(Mp+, S+): global terms on top of mech6 (residual fit on seed 3, validation on seed 4):
an intercept, the negative parts, and terms in the ratio r = S+/Mp+."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from mlib import VAR_Y, data    # noqa: E402
import cand_mech as cm          # noqa: E402

d3, d4 = data(4_000_000, 3), data(2_000_000, 4)
P = lambda v: np.maximum(v, 0)
r3, r4 = d3["y"] - cm.predict(d3, cm.P6), d4["y"] - cm.predict(d4, cm.P6)
print(f"mech6: validation {np.mean(r4 ** 2) / VAR_Y:.3%}")


def feats(d, names):
    M, S = P(d["Mp"]), P(d["S"])
    r = np.where(M > 0, S / np.maximum(M, 1e-12), 0)
    diag = d["aS"] == d["aMp"]
    F = {"1": np.ones_like(M), "S-": np.minimum(d["S"], 0), "Mp-": np.minimum(d["Mp"], 0), "S+ r": S * r, "S+ r^2": S * r * r,
         "1 diag": diag * 1.0, "S- diag": np.minimum(d["S"], 0) * diag}
    return np.column_stack([F[n] for n in names])


for names in (["1"], ["S-"], ["Mp-"], ["1", "S-", "Mp-"], ["S+ r"], ["1", "S-", "Mp-", "S+ r"], ["1", "S-", "Mp-", "S+ r", "S+ r^2"],
              ["1", "S-", "Mp-", "1 diag", "S- diag"]):
    c = np.linalg.lstsq(feats(d3, names), r3, rcond=None)[0]
    v = np.mean((r4 - feats(d4, names) @ c) ** 2) / VAR_Y
    print(f"  + {', '.join(names):42s}: validation {v:.3%}   coefficients {np.round(c, 3)}")
