"""Juniper, 2026-12-12.  The shape of what equation 14 of the report adds to the tape, as scores, for each age e.

Equation 14: with all four comparators off, tape mode k changes by  -(old gap) * sum_n kappa_n^k rho_n(e).
Read through the output weights this is one fixed pattern over the entries of the earlier inputs for each e, times
the old gap.  Entry of age a at the event step = score of the input that arrived a steps before the new maximum.
The old maximum is the entry of age e.  An entry of age a exists only if the event step is at least a.
Printed: the pattern per unit of old gap (score units), for rho_n(e) fitted, from the weights, and from the closed
form with the constants c_n; '*' marks the largest entry, '[ ]' the old maximum's.
Output: bump_shape.txt.   Run: python -B bump_shape.py   (imports handover_law.py, about 30 s)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import handover_law as L                                    # noqa: E402

VERSIONS = {"rho fitted per age": np.array([L.rho[ee] for ee in range(2, 10)]),
            "rho from the weights (level share + clock share)": L.rho_w,
            "closed form: constants c_n + clock share": L.rho_clock + L.CN}
out = []
for name, rho in VERSIONS.items():
    out.append(name)
    out.append("   e | entries of age 1..9 (score units per unit of old gap) | largest at age | events at this e whose step is below that age")
    for j, ee in enumerate(range(2, 10)):
        sc = sum(L.FAC[k] * np.real(-(L.KAP[k] @ rho[j]) * L.READ[k]) for k in L.TAPE4)      # 10 rows of U
        ent = np.array([sc[9 - a] for a in range(1, 10)])
        top = int(ent.argmax()) + 1
        cells = " ".join((f"[{v:6.1f}]" if a == ee else f" {v:6.1f} ") + ("*" if a == top else " ")
                         for a, v in zip(range(1, 10), ent))
        k_ = L.e == ee
        out.append(f"   {ee} | {cells} | {top} | {np.mean(L.E['te'][k_] < top):.3f}")
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "bump_shape.txt").write_text(txt + "\n", encoding="utf-8")
