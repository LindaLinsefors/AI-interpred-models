"""Numbers of report.md that follow from the weights alone (sections 2, 5 and 8), recomputed from the .npz.

Run:  python -B check_weights.py > check_weights.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
d = np.load(ROOT / "reverse-engineered-networks" / "1-algzoo-second-argmax-432" / "code" / "m16_10_weights.npz")
w, W, U = d["W_ih"][:, 0].astype(float), d["W_hh"].astype(float), d["W_out"].astype(float)
P, COMP = [4, 5, 9], [1, 6, 7, 8]
O = [n for n in range(16) if n not in P]
A = W[np.ix_(O, O)]
lam, V = np.linalg.eig(A)
Linv = np.linalg.inv(V)
order = np.argsort(-np.abs(lam))
k_level, k_runner = order[0], order[1]


def mode(k):
    c = Linv[k] @ W[O, 4]
    return lam[k].real, (Linv[k] / c).real, (V[:, k] * c).real      # eigenvalue, left vector (l @ W[O,4] = 1), right vector


lr, l, r = mode(k_runner)
ll, l_lev, r_lev = mode(k_level)
print(f"w_4 = {w[4]:.4f};  eigenvalues: level {ll:.5f}, runner {lr:.5f};  l_runner @ W[O,4] = {l @ W[O, 4]:.6f}")
print("l_runner by neuron: " + ", ".join(f"{n}: {v:+.3f}" for n, v in zip(O, l)))
print("r_runner by neuron: " + ", ".join(f"{n}: {v:+.3f}" for n, v in zip(O, r)))
print("  positive on", [n for n, v in zip(O, r) if v > 0], " negative on", [n for n, v in zip(O, r) if v < 0])

print("\nupdate rule of the runner coordinate, in units of w_4:")
print(f"  input term l @ w[O] / w_4 = {l @ w[O] / w[4]:+.4f}")
for n in P:
    print(f"  pulse of neuron {n}: l @ W[O,{n}] = {l @ W[O, n]:+.4f}")
c = {n: l[O.index(n)] * abs(w[n]) / w[4] for n in COMP}
print("  comparator coefficients l[n] |w_n| / w_4: " + ", ".join(f"{n}: {v:+.4f}" for n, v in c.items()))
print(f"  their sum = {sum(c.values()):+.4f}   (sum of the values rounded to two decimals: {sum(round(v, 2) for v in c.values()):+.2f})")
print(f"  input term + sum (all four comparators off) = {l @ w[O] / w[4] + sum(c.values()):+.4f} per unit of x_t")

s = U[:, O] @ r                                                     # entry i belongs to the input of age 9 - i
print("\nU[:, O] r_runner by age of the input 0..9: " + ", ".join(f"{v:+.3f}" for v in s[::-1]))

# Theta_5: pre-activation of neuron 5 at t+1 = W[5,O] h_t[O] + ...; coefficient of each mode coordinate / 18.009
# h_t[O] = sum_k zeta_k r_k, so the coefficient of zeta_k in W[5,O] h_t[O] is W[5,O] r_k
slope = w[5] + W[5, O] @ w[O]                                       # d pre_5(t+1) / d x_t through the resting map, all 13 on
print(f"\nneuron 5: slope of its pre-activation at t+1 in x_t (13 neurons on, pulses off) = {slope:.3f}")
# x_t enters h_t[O] as w[O] x_t + A h_{t-1}[O]; pre_5(t+1) = W[5,O] h_t[O] + ... = slope' x_t + W[5,O] A h_{t-1}[O]
s5 = W[5, O] @ w[O]
print(f"  W[5,O] w[O] = {s5:.3f};  Theta_5 coefficients -W[5,O] A r_k / (W[5,O] w[O]):"
      f" runner {-(W[5, O] @ A @ r) / s5:+.5f}, level {-(W[5, O] @ A @ r_lev) / s5:+.5f}")
w4 = w[4]
for cM, cS in ((1.9, 5.5), (1.86, 5.57), (1.9, 5.6)):
    aS = 0.01265 * w4 * cS
    aM = 0.01265 * w4 * cM - 0.02872 * w4 * 0.936
    print(f"  0.01265 w_4 ({cM} M + {cS} S) - 0.02872 * 0.936 w_4 M = {aS:.3f} S {aM:+.3f} M")
