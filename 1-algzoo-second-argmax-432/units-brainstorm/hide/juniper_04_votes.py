"""Juniper, 2026-12-30 (units brainstorm). The scores ('votes') for the simplest histories.

A. A lone maximum (x = 1 at one step, zeros elsewhere): votes by age of the input, at every age of the maximum,
   and their split into the part read from the core neurons (1,6,7,8,2,4,9) and from the rest.
   Guess before running (from one example): total within a few units of 0 everywhere, the two parts +-50 and cancelling.
B. Maximum 1 and runner-up s (0.5, 0.9, 0.2), zeros elsewhere, every pair of arrival steps, read at the last step:
   vote of the runner-up, of the maximum, the largest vote among the zeros that are at least two steps old,
   the vote of the newest input (a zero), all relative to the mean of the old zeros;
   neuron 5's threshold for the next input would need one more step, so instead: x* = the value of a NEW last input
   at which the network starts to name it (bisection), for the same history shortened by one step.
C. The comparators' threshold update written as  theta' = B max(theta, x) + (reads of other neurons):
   B[n, m] = W[n, m] |w_m| / |w_n|, its row sums (B 1 = 0 means a common shift of all four is forgotten), eigenvalues.
Output: juniper_04_votes.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, run, w   # noqa: E402

CORE = [1, 6, 7, 8, 2, 4, 9]
REST = [n for n in range(16) if n not in CORE]
out = []
P = out.append

# ---------- A
x = np.zeros(10); x[0] = 1.0
H = run(x)[0]
P("A. lone maximum x_0 = 1, zeros after. Votes by age of the input they refer to (age 0 = newest), mean over the ten removed.")
P("   row = age of the maximum (= step t). The maximum's own entry is marked by brackets.")
for part, idx in (("total", list(range(16))), ("core ", CORE), ("rest ", REST)):
    P(f"   {part}    age: " + " ".join(f"{a:7d}" for a in range(10)))
    for t in range(10):
        s = U[:, idx] @ H[t, idx]
        s = s - s.mean()
        by_age = s[::-1]                        # age a <-> position 9 - a
        P(f"   a_M = {t}       " + " ".join((f"[{v:5.1f}]" if a == t else f"{v:7.1f}") for a, v in enumerate(by_age)))
    P("")

# ---------- B
def xstar(prefix):
    """Smallest last input at which the network names the last input, for the 9-step history `prefix`."""
    lo, hi = -1.0, 3.0
    def named(v):
        return (U @ run(np.r_[prefix, v])[0, -1]).argmax() == 9
    if not named(hi) or named(lo):
        return np.nan
    for _ in range(40):
        mid = (lo + hi) / 2
        if named(mid):
            hi = mid
        else:
            lo = mid
    return hi


for s_val in (0.5, 0.9, 0.2):
    P(f"B. maximum 1 at step p_M, runner-up {s_val} at step p_S, zeros elsewhere; votes at the last step relative to the "
      f"mean vote of the zeros that are >= 2 steps old")
    P("   p_M p_S | runner-up   maximum   top old zero   newest zero | answer ok |  x* (9-step history)")
    for pM in range(0, 9):
        for pS in range(0, 9):
            if pM == pS:
                continue
            x = np.zeros(10); x[pM] = 1.0; x[pS] = s_val
            s = U @ run(x)[0, -1]
            zeros = [p for p in range(8) if p not in (pM, pS)]
            ref = s[zeros].mean()
            xs = xstar(x[:9]) if max(pM, pS) <= 8 else np.nan
            P(f"   {pM:3d} {pS:3d} | {s[pS] - ref:9.1f} {s[pM] - ref:9.1f} {s[zeros].max() - ref:12.1f} {s[9] - ref:12.1f} |"
              f" {'yes' if s.argmax() == pS else 'NO ':3s}       | {xs:6.3f}")
    P("")

# ---------- C
comp = [7, 1, 6, 8]
B = np.array([[W[n, m] * abs(w[m]) / abs(w[n]) for m in comp] for n in comp])
P("C. comparators in the order 7, 1, 6, 8.  theta'_n = sum_m B[n,m] max(theta_m, x) + (reads of neurons 2, 4, 9, ...)")
for i, n in enumerate(comp):
    P(f"   theta_{n}' <- " + " ".join(f"{B[i, j]:+.3f} th{m}" for j, m in enumerate(comp)) + f"     row sum {B[i].sum():+.4f}")
lam = np.linalg.eigvals(B)
P("   eigenvalues of B: " + ", ".join(f"{abs(l):.3f}@{np.degrees(np.angle(l)):.1f}deg" for l in lam))
P("   what one unit of each other neuron adds to a threshold (W[n, k] / |w_n|), neurons with an entry above 0.004:")
for i, n in enumerate(comp):
    P(f"   theta_{n}: " + ", ".join(f"n{k}: {W[n, k] / abs(w[n]):+.4f}" for k in range(16)
                                    if k not in comp and abs(W[n, k] / w[n]) > 0.004))
P("   same for neuron 4 (fires when x > theta_4; theta_4 = -(W[4] h)/w_4):")
P("   theta_4: " + ", ".join(f"n{k}: {-W[4, k] / w[4]:+.4f}" for k in range(16) if abs(W[4, k] / w[4]) > 0.002))

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_04_votes.txt").write_text(txt + "\n", encoding="utf-8")
