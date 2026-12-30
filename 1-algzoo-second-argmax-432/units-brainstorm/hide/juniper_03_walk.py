"""Juniper, 2026-12-30 (units brainstorm). Walk through forward passes in 'reader' coordinates.

For each step t, BEFORE the input x_t is read:
  thresholds theta_n = the input value at which neuron n switches (n = 4 and comparators 7, 1, 6, 8),
  M, S = largest and second largest of x_0..x_(t-1),  h_2 / 17.3,
and AFTER: which comparators are off, neuron 4's firing / w_4, neurons 5 and 9.
Then the scores by age, split into the part read from the core neurons (1,6,7,8,2,4,9) and from the rest.

Usage: python -B juniper_03_walk.py            (the reports' worked sequence and two others)
Output: juniper_03_walk.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w   # noqa: E402

COMP = [7, 1, 6, 8]
CORE = [1, 6, 7, 8, 2, 4, 9]
REST = [n for n in range(16) if n not in CORE]
out = []
P = out.append


def walk(x, name):
    x = np.asarray(x, float)
    P(f"=== {name}: x = {list(x)}")
    P("  t    x_t |    M      S  h2/17.3 | th4    th7    th1    th6    th8 | rho7  rho1  rho6  rho8 | off      n4/w4   h5     h9")
    h = np.zeros(16)
    for t in range(10):
        p = W @ h
        th = {n: -p[n] / w[n] for n in [4] + COMP}
        prev = np.sort(x[:t])[::-1]
        M = prev[0] if t >= 1 else np.nan
        S = prev[1] if t >= 2 else np.nan
        rho = {n: (th[n] - S) / (M - S) if t >= 2 else np.nan for n in COMP}
        pre = p + w * x[t]
        hn = np.maximum(pre, 0)
        off = "".join(str(n) for n in COMP if pre[n] <= 0)
        P(f"{t:3d} {x[t]:6.2f} | {M:5.2f} {S:6.2f} {h[2] / 17.3:6.2f}  | " + " ".join(f"{th[n]:6.2f}" for n in [4] + COMP)
          + " | " + " ".join(f"{rho[n]:5.2f}" for n in COMP) + f" | {off:6s} {hn[4] / w[4]:7.2f} {hn[5]:6.2f} {hn[9]:6.2f}")
        h = hn
    s = U @ h
    sc = U[:, CORE] @ h[CORE]
    sr = U[:, REST] @ h[REST]
    P("  scores at the last step, by position p (input x_p):")
    P("     p     " + " ".join(f"{p:7d}" for p in range(10)))
    P("     x_p   " + " ".join(f"{v:7.2f}" for v in x))
    P("     total " + " ".join(f"{v:7.1f}" for v in s - s.mean()))
    P("     core  " + " ".join(f"{v:7.1f}" for v in sc - sc.mean()))
    P("     rest  " + " ".join(f"{v:7.1f}" for v in sr - sr.mean()))
    P(f"     answer {int(s.argmax())}, true {int(np.argsort(x)[-2])}")
    P("")


walk([0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4], "worked sequence of the reports")
walk([1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "impulse")
walk([1.0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0], "max then runner-up, then nothing")
walk([0.5, 1.0, 0, 0, 0, 0, 0, 0, 0, 0], "runner-up then max, then nothing")
walk([1.0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0], "max, runner-up four steps later")
walk([0.5, 0, 0, 0, 1.0, 0, 0, 0, 0, 0], "runner-up, max four steps later")
walk([1.0, 0.5, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], "max, runner-up, then small inputs 0.2")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_03_walk.txt").write_text(txt + "\n", encoding="utf-8")
