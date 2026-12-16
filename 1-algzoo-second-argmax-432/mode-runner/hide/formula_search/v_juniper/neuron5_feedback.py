"""Juniper, 2026-12-12.  Does neuron 5 undo part of what is added to the runner coordinate?  (weights only, no data)

Neuron 5 is on one step after the event in every main-case state, so there h5(t_e+1) = W[5,:] h(t_e) exactly, and one
step later it adds (l_k . W[N,5]) h5 to mode coordinate k.  So a change d of mode j's coordinate at t_e (state change
d r_j) reaches mode k at t_e + 2 by two routes:
    resting map:   lambda_j^2 d            (k = j only)
    neuron 5:      (l_k . W[N,5]) (W[5,N] . r_j) d
Printed: the neuron-5 route for every pair, and for the runner mode the factor  1 + route / lambda^2,
which is what a fitted factor s on "what the comparators added at t_e" should be two steps later if the weights hold.
Runner's fitted s (mech_formula.txt): 0.90 pooled, 0.92 after an overtaking, 0.69 after a new runner-up.
Also the same through neuron 9 (on only after a new maximum) and neuron 4, for completeness.
Output: neuron5_feedback.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "mechanistic-report" / "hide"))
from common import ORD, W                                   # noqa: E402
from modes import IS_COMPLEX, LAM, LEFT, NAMES, RIGHT      # noqa: E402

ORD = np.array(ORD)
out = []
for p in (5, 9, 4):
    out.append(f"route through neuron {p}:  (l_k . W[N,{p}]) (W[{p},N] . r_j)   rows k = mode written, columns j = mode read"
               "  (complex modes: real part of the pair's contribution to a real coordinate, |.| shown)")
    out.append(f"{'':8s}" + "".join(f"{j:>9s}" for j in NAMES))
    for k in NAMES:
        row = f"{k:8s}"
        for j in NAMES:
            v = (LEFT[k] @ W[ORD, p]) * (W[p, ORD] @ RIGHT[j])
            row += f"{(abs(v) if (IS_COMPLEX[k] or IS_COMPLEX[j]) else v.real):9.3f}"
        out.append(row)
    out.append("")
lam = LAM["runner"].real
r5 = ((LEFT["runner"] @ W[ORD, 5]) * (W[5, ORD] @ RIGHT["runner"])).real
out.append(f"runner mode: eigenvalue {lam:.4f}; neuron-5 route {r5:+.4f}; so two steps after t_e a unit added at t_e is "
           f"{lam ** 2 + r5:.4f} = {1 + r5 / lam ** 2:.3f} x lambda^2")
out.append(f"W[5, N] . r_runner = {(W[5, ORD] @ RIGHT['runner']).real:+.5f}  (neuron 5's pre-activation per unit of the runner coordinate);"
           f"  l_runner . W[N, 5] = {(LEFT['runner'] @ W[ORD, 5]).real:+.4f}")
lv = ((LEFT["runner"] @ W[ORD, 5]) * (W[5, ORD] @ RIGHT["level"])).real
out.append(f"level -> runner through neuron 5: {lv:+.4f} per unit of the level coordinate")
txt = "\n".join(out)
print(txt)
(HERE / "neuron5_feedback.txt").write_text(txt + "\n", encoding="utf-8")
