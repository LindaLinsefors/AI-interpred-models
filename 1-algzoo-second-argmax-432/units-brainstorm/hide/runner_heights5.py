"""Runner, 2026-12-30 (units brainstorm, round 2). Cut by neuron group instead of by mode, inside a slice.

Ideal algorithm:  score(a) = x_a + T_a,  T_a = largest of the OTHER inputs.  In a slice (set of marks A):
    x_a = [a in A]             should sit in the 9 wave neurons:  one constant + one vector per marked age, no other rule;
    T_a = [A \\ {a} nonempty]   should sit in the 4 comparators:   1 everywhere if two or more marks; a notch at the mark if one.
Test on the 1023 zero-one histories, last input 0 (so comparators show T itself), and settled (newest mark >= 2 old):
 (1) scores read from the wave neurons only and from the comparators only, for a lone mark, and for sets of 2, 3, 4 marks,
     lined up on the marks;
 (2) how well 'constant + one vector per marked age' describes the wave neurons, for all n >= 1 together; and the comparators.
Output: runner_heights5.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

C, WV, PU = [1, 6, 7, 8], [0, 2, 3, 10, 11, 12, 13, 14, 15], [4, 5, 9]
bits = (np.arange(1024)[:, None] >> np.arange(10)) & 1
h = np.zeros((1024, 16))
for t in range(10):
    h = np.maximum(bits[:, t, None] * w + h @ W.T, 0)
marks = bits[:, ::-1]; n = marks.sum(1); newest = np.where(n > 0, marks.argmax(1), 99)
Us = U[::-1]
sw = h[:, WV] @ Us[:, WV].T; sc = h[:, C] @ Us[:, C].T; sp = h[:, PU] @ Us[:, PU].T
np.set_printoptions(precision=0, suppress=True, linewidth=200)
out = ["(1) scores by age 0..9 (mean over ages removed): from the wave neurons | from the comparators | both + pulse neurons", "    lone mark of age a"]
d = lambda s: s - s.mean()
fmt = lambda s, A: " ".join((f"[{v:+4.0f}]" if a in A else f" {v:+4.0f} ") for a, v in enumerate(d(s)))
for a in range(2, 10):
    q = 1 << (9 - a)
    out.append(f"   a = {a}: {fmt(sw[q], [a])} | {fmt(sc[q], [a])} | {fmt(sw[q] + sc[q] + sp[q], [a])}")
out.append("    two marks")
for A in ((2, 4), (2, 6), (3, 5), (3, 8), (4, 5), (4, 7), (5, 9)):
    q = sum(1 << (9 - a) for a in A)
    out.append(f"   {A}: {fmt(sw[q], A)} | {fmt(sc[q], A)} | {fmt(sw[q] + sc[q] + sp[q], A)}")
out.append("    three and four marks")
for A in ((2, 4, 7), (3, 5, 8), (2, 3, 6, 8)):
    q = sum(1 << (9 - a) for a in A)
    out.append(f"   {A}: {fmt(sw[q], A)} | {fmt(sc[q], A)} | {fmt(sw[q] + sc[q] + sp[q], A)}")
ages = np.arange(10)
out += ["", "(1b) mean over settled sets, ages >= 2: own entry minus the unmarked entries, by number of marks;  spread = sd of the unmarked entries",
        "   marks | wave neurons: marked - unmarked (spread) | comparators: marked - unmarked (spread) | total"]
for k in range(1, 7):
    q = np.flatnonzero((n == k) & (newest >= 2)); m = marks[q][:, 2:].astype(bool)
    r = []
    for s in (sw, sc, sw + sc + sp):
        x = s[q][:, 2:]
        r.append((np.mean([a[b].mean() - a[~b].mean() for a, b in zip(x, m)]), np.mean([a[~b].std() for a, b in zip(x, m)])))
    out.append(f"     {k}   |  {r[0][0]:+6.1f} ({r[0][1]:4.1f})      |  {r[1][0]:+6.1f} ({r[1][1]:4.1f})     |  {r[2][0]:+6.1f} ({r[2][1]:4.1f})")
settled = (n >= 1) & (newest >= 2)
out += ["", "(2) fits over the settled sets (each set the same weight): share of variance missed"]
G1 = np.concatenate([np.ones((1024, 1)), marks[:, 2:]], 1).astype(float)
G2 = np.concatenate([(n[:, None] == 1) * marks[:, 2:], (n[:, None] >= 2)], 1).astype(float)
G3 = np.concatenate([(n[:, None] == 1) * marks[:, 2:], (n[:, None] >= 2) * G1], 1).astype(float)
for lab, G in (("constant + one vector per marked age (9 vectors)", G1), ("lone mark free per age; two or more: one vector (9)", G2),
               ("lone mark free per age; two or more: constant + one vector per marked age (17)", G3)):
    line = f"   {lab:82s}"
    for nm, u in (("wave", WV), ("comparators", C)):
        Y = h[settled][:, u]; g = G[settled]
        co, *_ = np.linalg.lstsq(g, Y, rcond=None)
        line += f"  {nm}: {((Y - g @ co) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum():.3f}"
        S = Y @ Us[:, u].T; S = S - S.mean(1, keepdims=True); P = (g @ co) @ Us[:, u].T; P = P - P.mean(1, keepdims=True)
        line += f" (their scores {((S - P) ** 2).sum() / ((S - S.mean(0)) ** 2).sum():.3f})"
    out.append(line)
out += ["", "comparators' values / |w_n| after a 0 (that is T as each sees it), settled sets: mean (sd) over sets with n marks"]
for k in range(1, 7):
    q = (n == k) & (newest >= 2)
    out.append(f"   {k}: " + "  ".join(f"neuron {c}: {np.mean(h[q, c]) / -w[c]:.2f} ({np.std(h[q, c]) / -w[c]:.2f})" for c in C))
txt = "\n".join(out)
print(txt)
(HERE / "runner_heights5.txt").write_text(txt + "\n", encoding="utf-8")
