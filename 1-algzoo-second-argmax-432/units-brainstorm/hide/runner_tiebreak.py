"""Runner, 2026-12-30 (units brainstorm, round 2). The tie-break as one law, on two-input histories.

History: 1 at step 0, zeros, s at step e, zeros.  s < 1: a new runner-up; s > 1: an overtaking.  Read the margin
(score of the larger input - score of the smaller) k steps after the second one arrived.  The slices alone say 0.
Law for the conflict at the event, with rho_n = the comparator's threshold for the lone mark (value 1 = height 1):
   real  c_n = |w_n| (rho_n - s)^+ ;  slices  c_n = |w_n| [ rho_n (1 - s) + s (rho_n - 1)^+ ]            for s < 1
   real  c_n = |w_n| (rho_n - s)^+ ;  slices  c_n = |w_n| (rho_n - 1)^+                                  for s > 1
   conflict = real - slices  <= 0:   -|w_n| min(rho_n (1-s), (1-rho_n) s)  if 0 < rho_n < 1, s < 1;
                                     -|w_n| min(rho_n - 1, s - 1)          if rho_n > 1, s > 1;   else 0.
Neuron 4 likewise with its own threshold.  Then: margin predicted = slices' margin + (law at the comparators and neuron 4,
carried on by the resting map, neuron 5 and 9 included as linear readers? no: only the 13 non-pulse neurons).
Printed: actual margin | from the slices | from the law.
Output: runner_tiebreak.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                                          # noqa: E402

o = np.array(ORD); C = [1, 6, 7, 8]; Us = U[::-1]
A = W[np.ix_(o, o)]


def run(X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def hist(e, s, k):
    X = np.zeros((len(s), e + 1 + k)); X[:, 0] = 1; X[:, e] = s
    return X


k = 3                                                                    # read 3 steps after the second input
S1 = np.array([.1, .25, .4, .55, .7, .85, .95, 1.05, 1.25, 1.5, 2.0])
out = [f"margin (larger - smaller) {k} steps after the second input, in units of the larger input", "",
       "    e        s: " + "".join(f"{s:7.2f}" for s in S1)]
lone = [run(np.eye(1, e, 0))[0] if e else None for e in range(0, 8)]      # state when the lone mark is e - 1 old
err = []
for e in range(1, 7):
    X = hist(e, S1, k); h = run(X); big = np.maximum(1, S1)
    ab = np.where(S1 < 1, e + k, k); asm = np.where(S1 < 1, k, e + k)
    r = np.arange(len(S1)); mar = lambda H: (H @ Us.T)[r, ab] - (H @ Us.T)[r, asm]
    act = mar(h) / big
    lo, hi = np.minimum(1, S1), np.maximum(1, S1)
    both = run((X > 0).astype(float)); top = run((X >= hi[:, None]).astype(float))
    sl = lo[:, None] * both + (hi - lo)[:, None] * top; slm = mar(sl) / big
    pre = W @ lone[e]; rho = pre[C] / -w[C]; th4 = -pre[4] / w[4]
    d = np.zeros((len(S1), 16))
    for n, rn in zip(C, rho):
        real = -w[n] * np.maximum(rn - S1, 0)
        slc = -w[n] * np.where(S1 < 1, np.maximum(rn, 0) * (1 - S1) + S1 * np.maximum(rn - 1, 0), np.maximum(rn - 1, 0))
        d[:, n] = real - slc
    r4 = w[4] * np.maximum(S1 - th4, 0); s4 = w[4] * np.where(S1 < 1, S1 * max(1 - th4, 0), (S1 - 1) + max(1 - th4, 0)); d4 = r4 - s4
    dn = d[:, o]; dn = dn @ A.T + d4[:, None] * W[o, 4]
    for _ in range(k - 1):
        dn = dn @ A.T
    D = np.zeros((len(S1), 16)); D[:, o] = dn
    lawm = slm + mar(D) / big
    err.append((act - lawm, act - slm, act))
    f = lambda v: "".join(f"{x:+7.1f}" for x in v)
    out += [f"    {e}   actual     {f(act)}      rho = {np.round(rho, 2)}, neuron 4's threshold {th4:.2f}", f"        slices     {f(slm)}", f"        + law      {f(lawm)}"]
E = [np.concatenate(z) for z in zip(*err)]
out += ["", f"rms: actual margin {np.sqrt(np.mean(E[2] ** 2)):.1f};  missed by the slices {np.sqrt(np.mean(E[1] ** 2)):.1f};  missed by slices + law {np.sqrt(np.mean(E[0] ** 2)):.1f}"]
txt = "\n".join(out)
print(txt)
(HERE / "runner_tiebreak.txt").write_text(txt + "\n", encoding="utf-8")
