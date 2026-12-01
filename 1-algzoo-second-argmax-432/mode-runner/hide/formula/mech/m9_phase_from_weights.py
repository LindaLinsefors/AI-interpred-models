"""Phase of the comparator write from the weights.

When all four comparators are off (x_t a new maximum), the comparator term of the update rule of the runner
coordinate is  sum_n l_runner[n] |w_n| (x_t - theta_n(t)),  theta_n(t) = (W h_{t-1})_n / |w_n|.
The part that depends on the clock is  -l_runner[C] . W[C, Pbar] 2 Re(z r_clock) = -2 Re(z lambda_clock kappa_C),
kappa_C = sum_{n in C} l_runner[n] r_clock[n].  With z(t-1) = |z| e^{i phi}, the write is
-2 |z| |lambda_clock kappa_C| cos(phi + arg lambda_clock + arg kappa_C).  In the formula the phase variable is
42.75 (e - 1) = phase of z(t-1) advanced by one step, so the write is  +amp cos(42.75 (e - 1) - psi)  with
psi = 180 - arg(kappa_C) (mod 360).  Same for every other mode: its part of the write, per unit of its coordinate.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "mechanistic-report" / "hide"))
from common import COMP, ORD, w                       # noqa: E402
from modes import IS_COMPLEX, LAM, LEFT, NAMES, RIGHT  # noqa: E402

iC = [ORD.index(n) for n in COMP]
lr = np.real(LEFT["runner"])
print("runner dual vector on the comparators, times |w_n| / w_4 (the c_n of the update rule):",
      np.round(lr[iC] * np.abs(w[COMP]) / w[4], 3))
from common import W                                   # noqa: E402
launch = -(lr[iC] @ W[COMP, 4]) * w[4] / w[4]
clock_amp = 2 * abs(LAM["clock"] * (lr[iC] @ RIGHT["clock"][iC]))
print(f"\nlaunch (e = 1): neuron 4's pulse sets the thresholds directly; the write with all comparators off is "
      f"-l_runner[C] . W[C, 4] = {launch:.3f} per unit of the pulse / w_4;")
print(f"the clock-driven write has amplitude {clock_amp:.3f} per unit |z| / w_4, and z = h[4] one step after the pulse;"
      f" so g(1) = {launch / clock_amp:.3f} (the peak is 1)\n")
for name in NAMES:
    kap = lr[iC] @ RIGHT[name][iC]
    if IS_COMPLEX[name]:
        psi = (180 - np.degrees(np.angle(kap))) % 360
        print(f"{name:7s} kappa_C = {abs(kap):.4f} at {np.degrees(np.angle(kap)):7.1f} deg;  write per unit |z|/w_4:"
              f" {2 * abs(LAM[name] * kap) * w[4] / w[4]:.3f};  psi = {psi:.1f} deg  (peak at e = {1 + psi / 42.75:.2f})")
    else:
        print(f"{name:7s} kappa_C = {np.real(kap):+.4f};  write per unit coordinate: {-np.real(LAM[name] * kap):+.4f}")
