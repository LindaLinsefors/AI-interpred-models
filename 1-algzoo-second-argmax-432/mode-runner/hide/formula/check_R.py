"""Check (lead) of the sceptical reviewer's section-7 numbers: per cell of the two ages, y ~ A Mp+ + B S+ + C R+, where
R = the runner-up just before the event = S_{t - a_new - 1} (second largest of x_0 .. x_{t - a_new - 1}),
a_new = min(aS, aMp) off the diagonal and 0 on it.  Fitted on seed 12 (2,000,000 states), scored on the natural y of
seed 13.  Also: how often the third largest input T_t is R.  R is not one of the four quantities; this is a diagnosis.

Run:  python -B check_R.py > check_R.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from fdata import VAR_Y                      # noqa: E402
from runner_given_four import y_final        # noqa: E402
from runner_pairs_ages import states         # noqa: E402

P = lambda a: np.maximum(np.nan_to_num(a, neginf=0.0), 0)
AGE = 9 - np.arange(10)


def make(n, seed):
    s = states(np.random.default_rng(seed), n, "normal")
    diag = s["aS"] == s["aMp"]
    a_new = np.where(diag, 0, np.minimum(s["aS"], s["aMp"]))
    old = (AGE[None, :] > a_new[:, None]) & (AGE[None, :] <= s["t"][:, None])     # x_0 .. x_{t - a_new - 1}
    v = np.sort(np.where(old, s["X"], -np.inf), axis=1)
    return dict(y=y_final(s["X"]), Mp=s["Mp"], S=s["S"], aMp=s["aMp"], aS=s["aS"], T=s["top_val"][:, 2], R=v[:, -2], diag=diag,
                e=np.where(diag, s["aMp"], np.abs(s["aS"] - s["aMp"])), a_new=a_new)


tr, te = make(2_000_000, 12), make(1_000_000, 13)
both_old = ~tr["diag"] & (tr["a_new"] >= 2)
print("share of states with T_t = R (both inputs at least two steps old), by e = 1..7:",
      np.round([np.mean(tr["T"][both_old & (tr["e"] == k)] == tr["R"][both_old & (tr["e"] == k)]) for k in range(1, 8)], 2))
coef = {}
for extra in ("none", "T", "R"):
    pred = np.zeros(len(te["y"]))
    for am in range(1, 10):
        for a_s in range(10):
            g, h = (tr["aMp"] == am) & (tr["aS"] == a_s), (te["aMp"] == am) & (te["aS"] == a_s)
            if g.sum() < 50:
                continue
            cols = lambda q, k: [P(q["Mp"][k])] + ([] if am == a_s else [P(q["S"][k])]) + ([] if extra == "none" else [P(q[extra][k])])
            c = np.linalg.lstsq(np.column_stack(cols(tr, g)), tr["y"][g], rcond=None)[0]
            pred[h] = np.column_stack(cols(te, h)) @ c
            coef[extra, am, a_s] = c
    print(f"per cell, Mp+, S+{'' if extra == 'none' else ', ' + extra + '+'}: variance left on held-out states {((te['y'] - pred) ** 2).mean() / VAR_Y['normal']:.2%}")

print("\ncoefficients with R+ in the fit, averaged over the cells of each group; columns e = 1..7")
groups = {"runner-up after, a_new >= 2": lambda am, a_s: a_s < am and a_s >= 2, "runner-up before, a_new >= 2": lambda am, a_s: a_s > am and am >= 2,
          "x_t new runner-up (a_S = 0)": lambda am, a_s: a_s == 0, "x_t new maximum (diagonal)": lambda am, a_s: a_s == am}
for name, test in groups.items():
    diag = name.startswith("x_t new maximum")
    for j, label in ((0, "Mp+"), (1, "S+"), (2, "R+")) if not diag else ((0, "Mp+"), (1, "R+")):
        row = []
        for k in range(1, 8):
            vals = [c[j] for (ex, am, a_s), c in coef.items() if ex == "R" and test(am, a_s) and (am if a_s == am else abs(a_s - am)) == k]
            row.append(np.mean(vals) if vals else np.nan)
        print(f"  {name:30s} {label:4s}" + " ".join(f"{v:6.2f}" for v in row))
