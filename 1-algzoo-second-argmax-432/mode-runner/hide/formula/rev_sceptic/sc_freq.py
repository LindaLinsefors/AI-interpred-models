"""(a, e) The frequency claim of formula.md section 1 item 3 ("fitted values come out at 42.2 to 43.1 deg once the other
terms are in"): scan omega inside the formula of section 1 with a free phase (cos and sin of omega e off the diagonal,
of omega aM on it, shared amplitudes), all numbers refitted on seed 1; training MSE and bench variance left.  (reviewer)

Run:  python -B sc_freq.py > sc_freq.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_lib import bench, data, fit, predict, scores     # noqa: E402

d, b = data(2_000_000, 1), bench()
rows = []
for om in np.arange(36.0, 48.01, 0.5):
    w = np.radians(om)
    go = [lambda z, w=w: np.cos(w * z["e"]), lambda z, w=w: np.sin(w * z["e"])]
    gd = [lambda z, w=w: np.cos(w * z["aM"]), lambda z, w=w: np.sin(w * z["aM"])]
    c, _ = fit(d, go, gd)
    tr = ((d["y"] - predict(d, c, go, gd)) ** 2).mean() / 16.475
    l1, _ = scores(predict(b, c, go, gd), b)
    ph = np.degrees(np.arctan2(c[5], c[4])) / om
    rows.append((tr, om))
    print(f"omega {om:5.1f}: train {tr:.4%}  bench {l1:.3%}  peak at e = {ph:.2f}, amplitude {np.hypot(c[4], c[5]):.2f}")
print(f"best omega on training: {min(rows)[1]:.1f} deg")
