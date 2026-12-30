"""Juniper, 2026-12-30 (angle 'run the explanation').  The network's own mistakes, told in units.

For every sequence the network gets wrong (positive runner-up), follow the remembered values of the input it names (j)
and of the true runner-up (s) through the sequence, and find the step at which j got ahead of s for good:
   last step      the order was right after step 8 and the last input turned it (the read-out's kink terms), or the last
                  input is itself j or s
   at entry       j was ahead from the first step at which both had a remembered value
   at step t*     j got ahead at a later step; that step is classed by what x_t* was (below the floor, floor to runner-up,
                  runner-up to top, above the top) and by what had happened one or two steps before
Also: which input j is (the maximum, the third largest, another).
Guess written before running: more than half of the errors are made at a step with an input above the top or in the two
steps after one (release wave and its late marks); under a fifth at quiet steps with nothing before; under a fifth at the last step.
Output: juniper_38_error_anatomy.txt
"""
import sys

import numpy as np

from juniper_levels import HERE

d = np.load(HERE / "juniper_30_units_data.npz")
X, V, F, TOP, TH, ANS, XS = (d[k] for k in ("X", "V", "F", "TOP", "TH", "ANS", "XSTAR"))
n = len(X)
order = np.argsort(-X, 1)
pm, ps, p3 = order[:, 0], order[:, 1], order[:, 2]
ok = X[np.arange(n), ps] > 0
wrong = np.where(ok & (ANS[:, 9] != ps))[0]
out = []
P = out.append


def kind(s, t):
    x = X[s, t]
    if t == 0:
        return "first input"
    if x < F[s, t - 1]:
        return "below the floor"
    if x < XS[s, t - 1]:
        return "floor to runner-up"
    if x < TOP[s, t - 1]:
        return "runner-up to top"
    return "above the top"


rows = []
for s in wrong:
    j, r = ANS[s, 9], ps[s]
    who = "the maximum" if j == pm[s] else "the third largest" if j == p3[s] else "another input"
    if 9 in (j, r) or pm[s] == 9:
        rows.append((who, "last step: the last input is " + ("the maximum" if pm[s] == 9 else "the runner-up" if r == 9 else "named"), "", "")); continue
    D = V[s, :9, j] - V[s, :9, r]                         # after steps 0..8
    t1 = max(j, r)
    if not D[8] > 0:
        rows.append((who, "last step: order right after step 8, last input " + kind(s, 9), "", "")); continue
    ts = t1
    for t in range(8, t1, -1):
        if not D[t - 1] > 0:
            ts = t; break
    if ts == t1:
        late = "the runner-up" if r > j else "the named input"
        rows.append((who, "at entry of " + late + " (" + kind(s, t1) + ")", "", "")); continue
    before = [kind(s, ts - 1), kind(s, ts - 2) if ts >= 2 else ""]
    ctx = "one or two steps after an input above the top" if "above the top" in before else \
          "one or two steps after an input between runner-up and top" if "runner-up to top" in before else "nothing in the two steps before"
    rows.append((who, "at a step with an input " + kind(s, ts), ctx, ts))
P(f"{n} sequences; the network is wrong in {len(wrong)} of the {ok.sum()} with a positive runner-up.")
P("")
P("which input it names: " + ", ".join(f"{w} {np.mean([r[0] == w for r in rows]):.2f}" for w in ("the maximum", "the third largest", "another input")))
P("")
P("where the named input got ahead of the true runner-up for good (share of all errors | of which it names: maximum, third, another)")
cats = {}
for r in rows:
    key = r[1] if not r[1].startswith("at a step with an input below") else r[1] + "; " + r[2]
    cats.setdefault(key, []).append(r[0])
for key, v in sorted(cats.items(), key=lambda kv: -len(kv[1])):
    P(f"   {len(v) / len(rows):.3f}   {key:95s} | " + " ".join(f"{np.mean([w == c for w in v]):.2f}" for c in ("the maximum", "the third largest", "another input")))
grp = {"at the last step": 0, "at entry": 0, "at a step with an input above the top": 0, "at a step with an input between runner-up and top": 0,
       "at a quiet or nearly quiet step, one or two steps after an input above the top": 0, "at a quiet or nearly quiet step, other": 0}
for r in rows:
    if r[1].startswith("last step"):
        grp["at the last step"] += 1
    elif r[1].startswith("at entry"):
        grp["at entry"] += 1
    elif r[1].endswith("above the top"):
        grp["at a step with an input above the top"] += 1
    elif r[1].endswith("runner-up to top"):
        grp["at a step with an input between runner-up and top"] += 1
    elif "after an input above the top" in r[2]:
        grp["at a quiet or nearly quiet step, one or two steps after an input above the top"] += 1
    else:
        grp["at a quiet or nearly quiet step, other"] += 1
P("")
P("in six groups: " + "; ".join(f"{k} {v / len(rows):.2f}" for k, v in grp.items()))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_38_error_anatomy.txt").write_text(txt + "\n", encoding="utf-8")
