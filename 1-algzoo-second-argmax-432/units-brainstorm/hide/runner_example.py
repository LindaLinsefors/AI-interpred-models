"""Runner, 2026-12-30 (units brainstorm, round 3). The joint picture on Linda's example 2 (echo_example.png), real forward pass.

For every step t: remembered value of every input so far (Juniper's definition: the next input that would outscore it, found by
bisection; for the current input its own entry), split into the belt's side and the comparators' side:
   remembered(a) = [score(a) - score(newest entry if the next input were 0)] / slope,   slope = 57.2 + ... measured per state.
Also what the pulse neurons did.  Numbers only; the figure comes later if this reads well.
Output: runner_example.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

Us = U[::-1]
C, BELT = [1, 6, 7, 8], [0, 3, 10, 11, 12, 13, 14, 15]
step = lambda h, x: np.maximum(x * w + W @ h, 0)


def remembered(h, a, top):
    lo, hi = -2.0, top
    f = lambda x: (Us[0] - Us[a]) @ step(h, x)
    if f(hi) < 0:
        return np.nan
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if f(m) >= 0 else (m, hi)
    return hi


out = []
for name, x in (("example 2 of echo_example.png", [1.0, 0.2, -0.3, 0.5, 0.1, 0.7, -0.2, 0.9, 0.6, 0.3]),
                ("the worked sequence of the reports", [0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4])):
    out += [f"{name}: x = {x}", "  after x_t | n4   n5   n9  | thresholds of 4 | 1  6  7  8 for the next input |  L5  | remembered value of x_0 .. x_t   (M maximum, S runner-up)"]
    h = np.zeros(16)
    for t in range(10):
        h = step(h, x[t])
        th4 = -(W[4] @ h) / w[4]; th = (W[C] @ h) / -w[C]
        od = np.argsort(x[:t + 1])[::-1]
        r = [remembered(h, t + 1 - s, th4 - 1e-9) if t < 9 else np.nan for s in range(t + 1)]
        if t == 9:                                                       # last step: read the scores, in the same units
            s0 = step(h, 0.0) @ Us.T; r = [(s0[t + 1 - s] - s0[0]) / 60 if t + 1 - s < 10 else np.nan for s in range(t + 1)]
        lo, hi = -2.0, th4 - 1e-9
        for _ in range(40):
            m = (lo + hi) / 2; on = W[5] @ step(h, m) > 0
            lo, hi = (lo, m) if on else (m, hi)
        lab = lambda s: "M" if s == od[0] else ("S" if len(od) > 1 and s == od[1] else " ")
        out.append(f"  x_{t} = {x[t]:+.1f} | {h[4]:4.1f} {h[5]:4.1f} {h[9]:4.1f} |      {th4:5.2f}     | " + " ".join(f"{v:5.2f}" for v in th) + f"   | {hi:5.2f} | "
                   + "  ".join(f"{x[s]:+.1f}{lab(s)}:{v:5.2f}" for s, v in enumerate(r)))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "runner_example.txt").write_text(txt + "\n", encoding="utf-8")
