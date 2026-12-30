"""Runner, 2026-12-30 (units brainstorm, round 2). Truth tables: what each neuron does inside one slice.

A slice is a zero-one history; a mark arrives at step t.  n = number of marks before it.  Cases: first mark (n = 0), second
mark e steps after the first (n = 1), later marks (n >= 2).  All zero-one histories of length 10; mean over the histories
with the mark followed by zeros (so later marks don't mix in).  Values in units of 1 (one input of height 1).
Printed: pulse neurons 4 (at the step), 5 and 9 (one step later); comparators at the step (0 = switched off) and the step after;
then for all 16 neurons the change against 'no mark at t' 1, 2 and 3 steps later.
Output: runner_truth.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

C = [1, 6, 7, 8]


def states(X):
    h = np.zeros((len(X), 16)); out = []
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0); out.append(h)
    return np.stack(out, 1)


bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)
H = states(bits)
rows = {}
for t in range(0, 7):
    q = np.flatnonzero((bits[:, t] == 1) & (bits[:, t + 1:].sum(1) == 0))   # last mark at t, zeros after
    q0 = q - (1 << t)                                                    # the same history without that mark
    n = bits[q, :t].sum(1)
    last = np.where(n > 0, t - np.where(n > 0, (bits[q, :t] * (np.arange(t) + 1)).max(1, initial=0) - 1, 0), 0)
    for i, (a, b) in enumerate(zip(q, q0)):
        key = "first" if n[i] == 0 else (f"second, e = {int(last[i])}" if n[i] == 1 else ("third" if n[i] == 2 else "4th or later"))
        rows.setdefault(key, []).append((H[a, t:t + 4], H[b, t:t + 4]))
order = ["first"] + [f"second, e = {e}" for e in range(1, 7)] + ["third", "4th or later"]
out = ["a mark arrives at step t (zeros after): mean (sd over histories)", "",
       "                   |  neuron 4 at t   neuron 5 at t+1  neuron 9 at t+1 | comparators at t / |w|: 1, 6, 7, 8 | before the mark they would be      | comparators at t+1 / |w|"]
for k in order:
    a = np.array([r[0] for r in rows[k]]); b = np.array([r[1] for r in rows[k]])
    f = lambda v: f"{v.mean():6.2f} ({v.std():4.2f})"
    c = a[:, 0, C] / -w[C]; c0 = b[:, 0, C] / -w[C]; c1 = a[:, 1, C] / -w[C]
    out.append(f"   {k:15s} | {f(a[:, 0, 4])}  {f(a[:, 1, 5])}   {f(a[:, 1, 9])}  |  " + " ".join(f"{x:5.2f}" for x in c.mean(0)) + "          |  "
               + " ".join(f"{x:5.2f}" for x in c0.mean(0)) + "          |  " + " ".join(f"{x:5.2f}" for x in c1.mean(0)))
Us = U[::-1]
for d in (1, 2, 3):
    out += ["", f"change made by the mark in every neuron, {d} step(s) later"]
    out.append("                   " + " ".join(f"{i:6d}" for i in range(16)))
    for k in order:
        a = np.array([r[0][d] - r[1][d] for r in rows[k]]).mean(0)
        out.append(f"   {k:15s} " + " ".join(f"{v:+6.1f}" for v in a))
out += ["", "score of the marked input itself minus the mean of the other entries of age >= 1, 0..3 steps after it arrived; and of the first mark (second mark case)"]
for k in order:
    a = np.array([r[0] for r in rows[k]]); s = a @ Us.T                    # (cases, step, age)
    own = [s[:, d, d].mean() - np.delete(s[:, d, 1:], max(d - 1, 0), 1).mean() if d else s[:, 0, 0].mean() - s[:, 0, 1:].mean() for d in range(4)]
    line = f"   {k:15s} " + " ".join(f"{v:+6.1f}" for v in own)
    if k.startswith("second"):
        e = int(k[-1]); old = [s[:, d, d + e].mean() - s[:, d, d].mean() for d in range(4) if d + e < 10]
        line += "     first mark - second mark: " + " ".join(f"{v:+6.1f}" for v in old)
    out.append(line)
txt = "\n".join(out)
print(txt)
(HERE / "runner_truth.txt").write_text(txt + "\n", encoding="utf-8")
