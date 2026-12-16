"""Runner, 2026-12-16, Linda's question on example 2 of echo_example.png: x = (1.0, 0.2, -0.3, 0.5, 0.1, 0.7, -0.2, 0.9,
0.6, 0.3), where x_5 = 0.7 is a new runner-up and the network "barely registers" it (only comparator 8 switches off, a
little).  (a) Read the running answer U h_t at every step: is x_5 named as runner-up at steps 5 and 6, before x_7 = 0.9?
(b) Replace x_7 = 0.9 by 0.5: is x_5 named at the end?
Running answer: h_t equals h_9 of the sequence with 9 - t zeros in front, so the score of input x_p at step t is
U[9 - (t - p)] h_t (entry of age t - p).
PREDICTION (before running): (a) yes at both steps, margin over x_3 = 0.5 a few logits; (b) yes.
Output: echo_example2_readout.txt beside this script.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                        # noqa: E402

X2 = [1.0, 0.2, -0.3, 0.5, 0.1, 0.7, -0.2, 0.9, 0.6, 0.3]
out = []
for name, x in [("example 2 as in the figure", X2), ("example 2 with x_7 = 0.9 replaced by 0.5", X2[:7] + [0.5] + X2[8:])]:
    out += [f"{name}: x = {tuple(x)}", "  step  input   scores of x_0..x_t (running answer U h_t)" + " " * 40 +
            "named   true runner-up   margin of named over next"]
    h = np.zeros(16)
    for t in range(10):
        h = np.maximum(x[t] * w + W @ h, 0)
        s = np.array([U[9 - (t - p)] @ h for p in range(t + 1)])
        order = np.argsort(-s)
        srt = sorted(range(t + 1), key=lambda p: -x[p])
        true_s = f"x_{srt[1]} = {x[srt[1]]}" if t >= 1 else "-"
        margin = s[order[0]] - s[order[1]] if t >= 1 else float("nan")
        out.append(f"  {t:4d}  {x[t]:+.1f}   " + " ".join(f"{v:+7.1f}" for v in s).ljust(86)
                   + f"x_{order[0]}     {true_s:15s}  {margin:+6.1f}")
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "echo_example2_readout.txt").write_text(txt + "\n", encoding="utf-8")
