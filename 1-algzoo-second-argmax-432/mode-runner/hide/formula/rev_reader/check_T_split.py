"""Reader's check of formula.md, section 7 and section 1 item 4: T_t is called "the old runner-up", but for a pair at
least two steps old a later input below S_t can be third.  The per-cell fit of check_T.py (y ~ Mp+ + S+ + T+ in every
cell of the two ages) is repeated with separate coefficients of T+ for a T_t that arrived before the event (the
runner-up that the event displaced) and one that arrived after it.  Fit seed 12 (2,000,000 states), as check_T.py.

Run:  python -B check_T_split.py > check_T_split.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))    # hide/
from runner_given_four import y_final          # noqa: E402
from runner_pairs_ages import states           # noqa: E402

P = lambda a: np.maximum(a, 0)
s = states(np.random.default_rng(12), 2_000_000, "normal")
y, Mp, S, T = y_final(s["X"]), s["Mp"], s["S"], s["top_val"][:, 2]
aM, aS, aT = s["aMp"], s["aS"], s["top_age"][:, 2]
a_new = np.minimum(aS, aM)
late = aT < a_new                               # T_t arrived after the event (off the diagonal)
groups = {"runner-up after, a_new >= 2": lambda am, a_s: a_s < am and a_s >= 2,
          "runner-up before, a_new >= 2": lambda am, a_s: a_s > am and am >= 2}
coef = {}
for am in range(1, 10):
    for a_s in range(10):
        if a_s == am:
            continue
        g = (aM == am) & (aS == a_s)
        if g.sum() < 500:
            continue
        X = np.column_stack([P(Mp[g]), P(S[g]), P(T[g]) * ~late[g], P(T[g]) * late[g]])
        coef[am, a_s] = np.linalg.lstsq(X, y[g], rcond=None)[0], late[g].mean()
print("per cell y ~ Mp+ + S+ + T+ (T before the event) + T+ (T after the event); averaged over the cells of each group")
print("columns e = 1..7")
for name, test in groups.items():
    rows = {"S+": [], "T+, T before the event": [], "T+, T after the event": [], "share with T after the event": []}
    for e in range(1, 8):
        cs = [(c, sh) for (am, a_s), (c, sh) in coef.items() if test(am, a_s) and abs(a_s - am) == e]
        rows["S+"].append(np.mean([c[1] for c, _ in cs]) if cs else np.nan)
        rows["T+, T before the event"].append(np.mean([c[2] for c, _ in cs]) if cs else np.nan)
        rows["T+, T after the event"].append(np.mean([c[3] for c, _ in cs]) if cs else np.nan)
        rows["share with T after the event"].append(np.mean([sh for _, sh in cs]) if cs else np.nan)
    print(f"\n  {name}")
    for label, vals in rows.items():
        print(f"    {label:30s} " + " ".join(f"{v:6.2f}" for v in vals))
