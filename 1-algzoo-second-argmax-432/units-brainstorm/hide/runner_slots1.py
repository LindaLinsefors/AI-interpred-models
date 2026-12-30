"""Runner, 2026-12-30 (units brainstorm). What does each source write, seen in the scores by AGE instead of by mode?

Exact identity: h_t[N] = sum over sources of A^(steps since) (launched pattern) * amount, A = W[N, N] (see source_ledger.py).
Here: the score that one unit of each source puts on the entry of age a, k steps after the source fired.
  neuron p in {4, 5, 9} fires at step s: read directly by the scores at s (row 'k=0'), and from s+1 on through the pattern
  A^(k-1) W[N, p].
  an input x_s: pattern w[N] at s, A^k w[N] afterwards (row k), plus nothing else.
  a neuron n clipped at s by the amount c: pattern e_n at s, A^k e_n afterwards.
Age a counts back from the step at which the scores are read; an input that arrived j steps before the source fired is
at age k + j.
Idea to test: the eigenmodes with angles 0, 43, 83, 125, 180 degrees look like the Fourier modes of a shift register with
about 8 slots, so the launched patterns should look like bumps that move one entry per step.
Output: runner_slots1.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                                    # noqa: E402
from modes import IS_COMPLEX, LAM, LEFT, NAMES, RIGHT              # noqa: E402

o = np.array(ORD); A = W[np.ix_(o, o)]
Uage = U[::-1]                        # row a = age a
out = []


def table(title, first, pat, K=9, unit=1.0):
    out.append(title)
    out.append("    k | " + " ".join(f"a={a:<4d}" for a in range(10)))
    v = pat.copy()
    if first is not None:
        out.append(f"   {0:2d} | " + " ".join(f"{x:+6.2f}" for x in first * unit))
    for k in range(0 if first is None else 1, K):
        s = Uage[:, o] @ v * unit
        out.append(f"   {k:2d} | " + " ".join(f"{x:+6.2f}" for x in s))
        v = A @ v
    out.append("")


table("neuron 4, per unit of (x - theta_4), i.e. times w_4 = 10.16.  The input itself is at age k.", Uage[:, 4], W[o, 4], unit=w[4])
table("neuron 5, per unit of h[5].  The input that made it fire is at age k + 1.", Uage[:, 5], W[o, 5])
table("neuron 9, per unit of h[9].  The new maximum is at age k + 1.", Uage[:, 9], W[o, 9])
table("an input x = 1 through its input weights (no neuron switched).  The input is at age k.", None, w[o])
for n in (1, 6, 7, 8):
    table(f"comparator {n} switched off, per unit of (x - theta_{n}), i.e. times |w_{n}| = {abs(w[n]):.2f}.  x is at age k.", None,
          (o == n).astype(float), unit=abs(w[n]))
out.append("mode content of what each source writes (l_k . pattern; neuron 4 is 1 in every mode by normalisation)")
out.append("mode       |lambda| angle    n5       n9     input    c1 (|w|)  c6       c7       c8")
for k in NAMES:
    L = LEFT[k]
    vals = [L @ W[o, 5], L @ W[o, 9], L @ w[o]] + [L[list(o).index(n)] * abs(w[n]) for n in (1, 6, 7, 8)]
    f = (lambda z: f"{abs(z):7.2f}@{np.degrees(np.angle(z)):+4.0f}") if IS_COMPLEX[k] else (lambda z: f"{z.real:+7.2f}     ")
    out.append(f"{k:9s} {abs(LAM[k]):7.3f} {np.degrees(np.angle(LAM[k])):6.1f}  " + " ".join(f(v) for v in vals))
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots1.txt").write_text(txt + "\n", encoding="utf-8")
