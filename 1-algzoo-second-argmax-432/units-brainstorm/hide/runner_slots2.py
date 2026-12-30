"""Runner, 2026-12-30 (units brainstorm). What each reader sees of a mark, as a function of the age of the marked input.

Follows runner_slots1.py.  A "mark" = the pattern a source launches.  Readers: the threshold each neuron compares the next
input with.  For neuron n with input weight w_n:  pre = w_n x + W[n] h = |w_n| (theta_n - x) (comparators), or
w_4 (x - theta_4).  For neurons 5, 9 and the wave neurons, whose input weight is ~0, the pre-activation itself is printed.

Column e = age the marked input has when the NEXT input is compared (e = 1: the marked input is the previous one).
 (1) thresholds against a unit of (x - theta_4) fired by neuron 4 alone, resting map after that
 (2) the same for a unit of h[5]; for a unit of h[9]
 (3) "watch field" against "write field" of the comparators:
     write field of n: score put on the entry of age a by |w_n| e_n at the step n switches off (U[9-a, n] |w_n|)
     watch field of n: K_n(e) = 1 - rho_n(e), rho_n measured (table 3 of formula_main_case.md) for e = 1..7
Output: runner_slots2.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                                    # noqa: E402

o = np.array(ORD); A = W[np.ix_(o, o)]
out = []
READ = [1, 6, 7, 8, 4, 5, 9, 0, 2, 3, 10, 11, 12, 13, 14, 15]
scale = {n: 1 / abs(w[n]) for n in (1, 6, 7, 8)}; scale[4] = -1 / w[4]      # thresholds; theta_4 = -W[4] h / w_4


def show(title, p, unit, first_e):
    """Source = pulse neuron p firing by `unit`; at the next step readers see W[:, p]; then the resting map."""
    out.append(title)
    out.append("  reader | " + " ".join(f"e={e:<5d}" for e in range(first_e, 10)))
    rows = []
    v = None
    for j in range(10 - first_e):
        r = W[:, p] * unit if j == 0 else W[:, o] @ v * unit
        rows.append([r[n] * scale.get(n, 1.0) for n in READ])
        v = W[o, p] if j == 0 else A @ v
    for i, n in enumerate(READ):
        tag = "theta" if n in scale else "pre  "
        out.append(f"  {tag} {n:2d}| " + " ".join(f"{row[i]:+7.2f}" for row in rows))
    out.append("")


show("(1) neuron 4 fired by one unit of (x - theta_4) at the marked input's own step", 4, w[4], 1)
show("(2a) neuron 5 fired by one unit, one step after the marked input", 5, 1.0, 2)
show("(2b) neuron 9 fired by one unit, one step after the marked input", 9, 1.0, 2)

rho = {1: [0.84, -0.01, 0.30, 0.84, 1.26, 1.36, 1.11], 6: [-0.04, 0.69, 1.05, 1.17, 1.07, 0.83, 0.58],
       7: [1.02, 1.01, 1.00, 0.87, 0.71, 0.61, 0.61], 8: [-0.03, 0.31, 0.05, 0.06, 0.43, 0.95, 1.34]}
out.append("(3) comparators: watch field K_n(e) = 1 - rho_n(e) (measured), write field |w_n| U[9-a, n] (weights), ages 1..7 (write: 0..9)")
for n in (1, 6, 7, 8):
    K = 1 - np.array(rho[n]); wr = np.array([U[9 - a, n] * abs(w[n]) for a in range(10)])
    out.append(f"  n={n} watch      " + " ".join(f"{x:+7.2f}" for x in K))
    out.append(f"      write a=1..7 " + " ".join(f"{x:+7.1f}" for x in wr[1:8]) + f"   (a=0 {wr[0]:+.1f}, a=8 {wr[8]:+.1f}, a=9 {wr[9]:+.1f})"
               f"   correlation {np.corrcoef(K, wr[1:8])[0, 1]:+.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots2.txt").write_text(txt + "\n", encoding="utf-8")
