"""Runner, 2026-12-30 (units brainstorm). Is the comparators' write a repayment of neuron 4's penalty, on the same cell?

One maximum of size 1 (nothing before it) fires neuron 4 (amount 1) and, one step later, neuron 5 and neuron 9; then
zeros; e steps later a much larger input arrives and switches all four comparators off.  Exact network, one clean run per e.
Compares, for the 13 non-pulse neurons right AFTER the event step, the run with the comparators switched off against the
same run in which the comparators are let go negative at that step (linear).  The difference is what "switching off"
wrote.  Printed one step later too (where the echo of the large input is gone).
 (1) the difference in slots, and in level / clock; beside it the penalty neuron 4 had left there
 (2) the same for a new runner-up: input x between 0 and the maximum
Output: runner_slots5.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, LEFT, SLOT, U, W, o, w                      # noqa: E402

C = [1, 6, 7, 8]
lev, clk = LEFT["level"].real, LEFT["clock"]
out = []


def state(e, M=1.0):
    """State e - 1 steps after a lone maximum M (so the next input finds it e steps old)."""
    h = np.maximum(M * w, 0)
    for _ in range(e - 1):
        h = np.maximum(W @ h, 0)
    return h


def f(z):
    return f"{abs(z):5.2f}@{np.degrees(np.angle(z)):+5.0f}"


hdr = "   e | " + " ".join(f"m[{a}]  " for a in range(2, 10)) + "|  level   clock"
out += ["(1) overtaking by a very large input: what the four comparators write by switching off, minus the part proportional to the",
        "    new input (which only cancels its echo).  Maximum = 1, e = its age at the event.  Slots: age at the event step.", hdr]
for e in range(1, 10):
    h = state(e)
    th = np.array([W[n] @ h / abs(w[n]) for n in C])
    pat = np.zeros(16)
    pat[C] = -th * np.abs(w[C])                                          # (x - theta_n)|w_n| without the x part
    s = SLOT @ pat[o]
    out.append(f"  {e:2d} | " + " ".join(f"{v:+6.1f}" for v in s) + f" | {lev @ pat[o]:+6.2f}  {f(clk @ pat[o])}")
out += ["", "    what was there before (state just before the event, carried one step by the resting map)", hdr]
for e in range(1, 10):
    h = state(e)
    v = A @ h[o] + W[o][:, [4, 5, 9]] @ h[[4, 5, 9]]
    out.append(f"  {e:2d} | " + " ".join(f"{x:+6.1f}" for x in SLOT @ v) + f" | {lev @ v:+6.2f}  {f(clk @ v)}")
out += ["", "    sum of the two = what is left after the event", hdr]
for e in range(1, 10):
    h = state(e)
    v = A @ h[o] + W[o][:, [4, 5, 9]] @ h[[4, 5, 9]]
    v = v.copy()
    v[[list(o).index(n) for n in C]] = 0
    out.append(f"  {e:2d} | " + " ".join(f"{x:+6.1f}" for x in SLOT @ v) + f" | {lev @ v:+6.2f}  {f(clk @ v)}")
out += ["", "(1b) the score of the old maximum's own entry and the best other entry, before / written / after (scores read at the event step,",
        "     without the new input's own echo)", "   e |  before: own, best other | written: own, best other | after: own, best other"]
Us = U[::-1][:, o]
for e in range(1, 10):
    h = state(e)
    v = A @ h[o] + W[o][:, [4, 5, 9]] @ h[[4, 5, 9]]
    vv = v.copy(); idx = [list(o).index(n) for n in C]; vv[idx] = 0
    line = f"  {e:2d} | "
    for z in (v, vv - v, vv):
        s = Us @ z; oth = np.delete(s, [0, e]) if e > 0 else s
        line += f"  {s[e]:+7.1f} {oth.max():+7.1f}   |"
    out.append(line)
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots5.txt").write_text(txt + "\n", encoding="utf-8")
