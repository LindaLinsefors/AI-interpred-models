"""Juniper, 2026-12-30 (round 3). In a zero-one history with exactly two marks, where is neuron 5's level, and at what
value is a later zero remembered?  (Units: the marks' height = 1.)  Eight inputs read; ones at steps i < j <= 5.
Why: the sum over slices credits an unmarked late input with this much per unit of height between its own value and S.
Guess before running: level and remembered value of the late zeros are between 0.8 and 1.0.
Output: juniper_16_pair_floor.txt
"""
import sys
import numpy as np
from juniper_levels import HERE, levels, step

rows = []
for i in range(0, 5):
    for j in range(i + 1, 6):
        x = np.zeros((1, 8)); x[0, i] = 1; x[0, j] = 1
        h = np.zeros((1, 16))
        for t in range(8):
            h = step(h, x[:, t])
        lv = levels(h, n_old=8)
        c = lv["C"][0][::-1]                      # index s = input s
        late = [c[s] for s in range(j + 1, 8)]
        early = [c[s] for s in range(0, j) if s != i]
        rows.append((i, j, lv["L5"][0], lv["xstar"][0], c[i], c[j], np.nanmean(late), np.nanmin(late), np.nanmax(late),
                     np.nanmean(early) if early else np.nan))
out = ["two marks of height 1 at steps i < j, zeros elsewhere, eight inputs read; levels for the next input",
       "  i  j |   L5   xstar | r(first mark) r(second mark) | zeros after j: mean  min  max | zeros before j: mean"]
for r in rows:
    out.append(f"  {r[0]}  {r[1]} | {r[2]:5.2f} {r[3]:6.2f} | {r[4]:10.2f} {r[5]:13.2f} | {r[6]:15.2f} {r[7]:5.2f} {r[8]:5.2f} | {r[9]:8.2f}")
a = np.array(rows)
out.append(f"over the 15 pairs: L5 mean {np.nanmean(a[:, 2]):.2f} (min {np.nanmin(a[:, 2]):.2f}, max {np.nanmax(a[:, 2]):.2f}); "
           f"late zeros remembered at mean {np.nanmean(a[:, 6]):.2f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_16_pair_floor.txt").write_text(txt + "\n", encoding="utf-8")
