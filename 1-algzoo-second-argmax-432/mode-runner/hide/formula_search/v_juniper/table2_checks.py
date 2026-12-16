"""Juniper, 2026-12-11: small checks for formula_main_case.md.
1. Level + clock cosine fitted to each row of its table 2 over e = 2..7 (largest error, phase; error at e = 1).
2. Which neurons feed neuron 5, and what neuron 5 and neuron 9 write into the runner coordinate.
Output: table2_checks.txt.   Run: python -B table2_checks.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent))
from runner_given_four import L, ORD, W, w                  # noqa: E402

D = np.pi / 180
rows = {"new runner-up c_S": [6.35, 6.98, 7.10, 6.13, 4.04, 1.98, 1.45], "new runner-up c_prev": [0.51, 0.47, 0.58, 1.09, 2.83, 4.13, 4.40],
        "overtaking c_S": [6.49, 6.57, 6.53, 5.38, 3.05, 1.00, 0.60], "overtaking c_prev": [0.37, 0.46, 0.47, 1.40, 3.25, 4.96, 5.53]}
e = np.arange(1, 8)
out = ["level + cosine at 42.75 deg per step fitted on e = 2..7: level, amplitude, phase (steps) | largest error on e = 2..7 | error at e = 1"]
for name, c in rows.items():
    c = np.array(c)
    B = np.column_stack([np.ones(7), np.cos(42.75 * D * e), np.sin(42.75 * D * e)])
    b = np.linalg.lstsq(B[1:], c[1:], rcond=None)[0]
    A, ph = np.hypot(b[1], b[2]), np.arctan2(b[2], b[1]) / (42.75 * D)
    res = c - B @ b
    out.append(f"{name}: {b[0]:.2f}, {A:.2f}, {ph:.2f} | {np.abs(res[1:]).max():.2f} | {res[0]:+.2f}")
ORD = np.array(ORD)
lw = L @ W[np.ix_(ORD, [4, 5, 9])]
out += ["", "what one unit of a pulse neuron's activity writes into zeta_runner / w_4 on the next step (neurons 4, 5, 9): "
        + " ".join(f"{v:+.3f}" for v in lw) + f"   (times w_4 = {w[4]:.3f}: " + " ".join(f"{v * w[4]:+.3f}" for v in lw) + ")",
        "input weights of neurons 4, 5, 9: " + " ".join(f"{w[n]:+.2f}" for n in (4, 5, 9)),
        "row of W_hh into neuron 5, by source neuron 0..15: " + " ".join(f"{v:+.2f}" for v in W[5]),
        "row of W_hh into neuron 9, by source neuron 0..15: " + " ".join(f"{v:+.2f}" for v in W[9])]
(HERE / "table2_checks.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
