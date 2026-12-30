"""Runner, 2026-12-30 (units brainstorm, round 2). What does the network keep about a SET of marks (zero-one history)?

Guess, per height slice:   level  = 1 if there is any mark;
                           hand   = points at the mark if there is exactly one, else 0;
                           cells  = the marks, if there are two or more (a lone mark needs none).
All 1023 non-empty zero-one histories, state after the last step; ages 0 and 1 of the newest marks are kept apart, so sets are
split by the age of the newest mark (>= 2 = settled).  Units: one input of 1 (level and clock coordinates / w_4 = 10.157).
Output: runner_heights2.txt
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import LEFT, SLOT, U, W, o, w                          # noqa: E402

C = [1, 6, 7, 8]


def final(X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


bits = (np.arange(1024)[:, None] >> np.arange(10)) & 1
H = final(bits.astype(float)); Ho = H[:, o]
marks = bits[:, ::-1]                                                     # marks[:, a] = input of age a is 1
num = marks.sum(1); newest = np.where(num > 0, marks.argmax(1), 99); oldest = np.where(num > 0, 9 - marks[:, ::-1].argmax(1), -1)
L = (Ho @ LEFT["level"]).real / w[4]; Z = Ho @ LEFT["clock"] / w[4]; run = (Ho @ LEFT["runner"]).real / w[4]
cells = Ho @ SLOT.T                                                      # contents of the cells of ages 2..9
sc = H @ U[::-1].T                                                       # score by age
lone = {a: Z[1 << (9 - a)] for a in range(10)}                            # hand of a lone mark, by age
out = ["settled sets (newest mark at least 2 old), by number of marks: mean (sd)",
       "   marks  sets |   level        |hand| / lone hand   runner coordinate |  cell of a marked input   cell of an unmarked input | scores: marked - unmarked (ages >= 2)"]
for k in range(1, 9):
    q = np.flatnonzero((num == k) & (newest >= 2))
    if len(q) == 0:
        continue
    mk = marks[q][:, 2:].astype(bool); c = cells[q]; s = sc[q][:, 2:]
    ref = np.array([abs(lone[a]) for a in newest[q]])
    hh = np.abs(Z[q]) / ref
    un = c[~mk]
    dif = [s[i][mk[i]].mean() - s[i][~mk[i]].mean() for i in range(len(q)) if (~mk[i]).any()]
    out.append(f"     {k}   {len(q):4d} |  {L[q].mean():.2f} ({L[q].std():.2f})     {hh.mean():.2f} ({hh.std():.2f})         {run[q].mean():5.2f} ({run[q].std():.2f})     |"
               f"    {c[mk].mean():+6.2f} ({c[mk].std():.2f})         {un.mean():+6.2f} ({un.std():.2f})        |  {np.mean(dif) if dif else np.nan:+6.1f}")
out += ["", "one mark, by its age a:  level, hand (length, angle), runner, cells of ages 2..9 (own cell in brackets), scores by age 0..9"]
np.set_printoptions(precision=1, suppress=True, linewidth=220)
for a in range(2, 10):
    q = 1 << (9 - a)
    cc = " ".join(f"[{v:+5.1f}]" if j + 2 == a else f" {v:+5.1f} " for j, v in enumerate(cells[q]))
    out.append(f"   a = {a}: {L[q]:.2f}  {abs(Z[q]):.2f} @ {np.degrees(np.angle(Z[q])) % 360:4.0f}  {run[q]:5.2f} | {cc} | {sc[q]}")
out += ["", "two marks, newest at age 2, older at age 2 + e: level, hand relative to the lone hand of the older mark (length @ angle), runner, cells 2..9, score of older - newer, score of the best other - best of the two"]
for b in (2, 4):
    for e in range(1, 10 - b):
        q = (1 << (9 - b)) + (1 << (9 - b - e))
        r = Z[q] / lone[b + e]
        cc = " ".join(f"[{v:+5.1f}]" if j + 2 in (b, b + e) else f" {v:+5.1f} " for j, v in enumerate(cells[q]))
        s = sc[q]; oth = max(s[x] for x in range(10) if x not in (b, b + e))
        out.append(f"   ages {b}, {b + e}: {L[q]:.2f}  {abs(r):.2f} @ {np.degrees(np.angle(r)):+4.0f}  {run[q]:5.2f} | {cc} | {s[b + e] - s[b]:+6.1f} {oth - max(s[b], s[b + e]):+6.1f}")
right = np.array([marks[q][sc[q].argmax()] for q in range(1024)])
for k in range(2, 10):
    q = num == k
    out.append(f"   {k} marks: the top score is on a marked input in {right[q].mean():.3f} of {q.sum()} sets; settled {right[q & (newest >= 2)].mean() if (q & (newest >= 2)).any() else np.nan:.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_heights2.txt").write_text(txt + "\n", encoding="utf-8")
