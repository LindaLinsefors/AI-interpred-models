"""Runner, 2026-12-30 (units brainstorm). A new runner-up should shorten the hand from M to M - x and leave its angle alone.

Clean runs: a lone maximum M = 1, zeros, then x = u (0 < u < 1) when the maximum is e steps old.  The clock coordinate right
after x, divided by what the resting map would have carried there (complex number).  The rule 'the hand holds the lead'
says 1 - u.  Beside it: which comparators x switched off, and the thresholds two steps later against the rule
theta_n = S' + rho_n (M - S') with the new runner-up S' = u.
Output: runner_hand.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, LEFT, U, W, o, w                            # noqa: E402

C = [1, 6, 7, 8]; aw = np.abs(w[C]); clk = LEFT["clock"]
rho = np.zeros((12, 4)); v = W[o, 4] * w[4]; rho[1] = W[C, 4] * w[4] / aw
for e in range(2, 12):
    rho[e] = W[np.ix_(C, o)] @ v / aw; v = A @ v
step = lambda h, x: np.maximum(W @ h + w * x, 0)
out = ["hand after x = u, relative to the hand without x: length @ angle change (degrees); rule: 1 - u @ 0;  off = comparators switched off", ""]
us = (0.25, 0.5, 0.75, 0.95)
out.append("   e | " + " | ".join(f"        u = {u:4.2f}          " for u in us))
for e in range(1, 9):
    line = []
    h0 = np.maximum(w, 0)
    for _ in range(e - 1):
        h0 = step(h0, 0.0)
    for u in us:
        a, b = step(h0, u), step(h0, 0.0)
        # compare one step later: neuron 4 / 5 pulses of x itself are then in N; use the comparators' effect at the step itself
        za, zb = clk @ a[o], clk @ b[o]
        r = (za - clk @ (w[o] * u)) / zb
        off = [n for n in C if a[n] == 0]
        line.append(f"{abs(r):4.2f} @ {np.degrees(np.angle(r)):+4.0f}  off {','.join(map(str, off)) or '-':8s}")
    out.append(f"   {e} | " + " | ".join(line))
out += ["", "thresholds met by the input 3 steps after x (rule in brackets), M = 1"]
out.append("   e   u  |   theta_1        theta_6        theta_7        theta_8       theta_4 (rule 1)")
for e in (1, 2, 3, 4, 5, 6):
    h0 = np.maximum(w, 0)
    for _ in range(e - 1):
        h0 = step(h0, 0.0)
    for u in (0.5, 0.95):
        h = step(h0, u)
        for _ in range(2):
            h = step(h, 0.0)
        th = W[C] @ h / aw; rule = u + rho[e + 3] * (1 - u)
        out.append(f"   {e}  {u:4.2f} | " + "  ".join(f"{x:+5.2f} ({y:+5.2f})" for x, y in zip(th, rule)) + f"   {-(W[4] @ h) / w[4]:+5.2f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_hand.txt").write_text(txt + "\n", encoding="utf-8")
