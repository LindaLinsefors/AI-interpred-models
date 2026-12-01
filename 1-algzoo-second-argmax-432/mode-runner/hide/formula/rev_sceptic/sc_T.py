"""(c) Does the diagnosis with T_t (formula.md section 7) show what is claimed?  (reviewer)

1. check_T.py's per-cell fit y ~ A Mp+ + B S+ + C T+ (cell = the two ages), with ALL coefficients printed (check_T.py
   does not print A), refitted on three independent seeds (12, 14, 15) to see how stable the group averages are, and
   the spread over the cells of a group.
2. Collinearity: the correlation of S+ and T+ within a cell, and the variance inflation of B.
3. T_t against the runner-up just before the event (R: the second largest input that arrived before the newer input
   of the pair; at a new maximum or a new runner-up R = S_(t-1)).  T_t = R unless a later input came between.
4. Exact local derivatives of y with respect to the inputs that hold M_(t-1), S_t, T_t (the network is piecewise linear;
   gates held), averaged per group and e, against the regression coefficients on the same states (all three > 0.1).
Groups as in check_T.py.

Run:  python -B sc_T.py > sc_T.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_lib import VAR_Y, data     # noqa: E402
from common import ORD, W, w        # noqa: E402
from modes import LEFT              # noqa: E402

L = np.real(LEFT["runner"]) / w[4]
P = lambda a: np.maximum(np.nan_to_num(a, neginf=0.0), 0)
AGE = 9 - np.arange(10)


def prep(q):
    q["e"] = np.where(q["aS"] == q["aMp"], q["aMp"], np.abs(q["aS"] - q["aMp"]))
    q["aT"] = q["top_age"][:, 2] if "top_age" in q else None
    ev = np.where(q["aS"] == q["aMp"], 0, np.minimum(q["aS"], q["aMp"]))           # age of the event
    win = np.where((AGE[None, :] > ev[:, None]) & (AGE[None, :] <= q["t"][:, None]), q["X"], -np.inf)
    o = np.argsort(-win, 1)
    q["R"] = np.take_along_axis(win, o[:, 1:2], 1)[:, 0]
    q["aR"] = 9 - o[:, 1]
    return q


def load(n, seed):
    from fdata import states, y_final       # the full state dictionary (X, top_age, ...) of fdata.data's generator
    s = states(np.random.default_rng(seed), n, "normal")
    q = dict(y=y_final(s["X"]), X=s["X"], t=s["t"], Mp=s["Mp"], S=s["S"], aMp=s["aMp"], aS=s["aS"],
             T=s["top_val"][:, 2], top_age=s["top_age"])
    return prep(q)


GROUPS = (("after, a_new >= 2", lambda am, a_s: a_s < am and a_s >= 2), ("before, a_new >= 2", lambda am, a_s: a_s > am and am >= 2),
          ("after, a_S = 0 (x_t new runner-up)", lambda am, a_s: a_s == 0), ("diagonal (x_t new maximum)", lambda am, a_s: a_s == am))
cells = [(am, a_s) for am in range(1, 10) for a_s in range(10)]


def cell_fit(q, third="T", sub=None):
    """Per cell: coefficients (A, B, C) of y ~ A Mp+ + B S+ + C third+ (B absent on the diagonal -> nan)."""
    out = {}
    for am, a_s in cells:
        g = (q["aMp"] == am) & (q["aS"] == a_s) & (True if sub is None else sub)
        if g.sum() < 200:
            continue
        cols = [P(q["Mp"][g])] + ([] if am == a_s else [P(q["S"][g])]) + [P(q[third][g])]
        c = np.linalg.lstsq(np.column_stack(cols), q["y"][g], rcond=None)[0]
        out[am, a_s] = np.array([c[0], np.nan, c[1]]) if am == a_s else c
    return out


def group_table(coef, label):
    print(f"  {label}")
    for name, test in GROUPS:
        for j, lab in enumerate(("Mp+", "S+ ", "T+ ")):
            if name.startswith("diagonal") and j == 1:
                continue
            row = []
            for e in range(1, 9):
                v = [c[j] for (am, a_s), c in coef.items() if test(am, a_s) and (abs(a_s - am) if a_s != am else am) == e]
                row.append((np.mean(v), np.min(v), np.max(v)) if v else (np.nan,) * 3)
            print(f"    {name:36s} {lab} " + " ".join(f"{m:6.2f}" for m, _, _ in row)
                  + "   | cell range: " + " ".join(f"[{lo:.1f},{hi:.1f}]" for _, lo, hi in row if np.isfinite(lo)))


tr = {sd: load(2_000_000, sd) for sd in (12, 14, 15)}
te = load(1_000_000, 13)

print("1. per-cell fits y ~ A Mp+ + B S+ + C T+ ; group averages over the cells for e = 1..8 (cell range at the end)")
for sd, q in tr.items():
    coef = cell_fit(q)
    pred = np.zeros(len(te["y"]))
    for (am, a_s), c in coef.items():
        h = (te["aMp"] == am) & (te["aS"] == a_s)
        cols = [P(te["Mp"][h])] + ([] if am == a_s else [P(te["S"][h])]) + [P(te["T"][h])]
        pred[h] = np.column_stack(cols) @ c[np.isfinite(c)]
    print(f"\n fit seed {sd}: variance left on seed 13: {((te['y'] - pred) ** 2).mean() / VAR_Y['normal']:.2%}")
    group_table(coef, "coefficients")

q = tr[12]
print("\n2. collinearity within the cells (seed 12): mean over the cells of corr(S+, T+) and the variance inflation"
      " factor of S+ in (Mp+, S+, T+)")
for name, test in GROUPS[:3]:
    cr, vif = [], []
    for e in range(1, 9):
        cc, vv = [], []
        for am, a_s in cells:
            if not (test(am, a_s) and abs(a_s - am) == e):
                continue
            g = (q["aMp"] == am) & (q["aS"] == a_s)
            if g.sum() < 200:
                continue
            X = np.column_stack([P(q["Mp"][g]), P(q["S"][g]), P(q["T"][g])])
            cc.append(np.corrcoef(X[:, 1], X[:, 2])[0, 1])
            Xc = X - X.mean(0)
            vv.append(np.linalg.inv(np.corrcoef(Xc.T))[1, 1])
        cr.append(np.mean(cc) if cc else np.nan); vif.append(np.mean(vv) if vv else np.nan)
    print(f"  {name:36s} corr: " + " ".join(f"{v:5.2f}" for v in cr) + "   VIF: " + " ".join(f"{v:5.1f}" for v in vif))

print("\n3. T_t against R (the runner-up just before the event); share of states with T_t = R, by group and e:")
for name, test in GROUPS:
    row = []
    for e in range(1, 9):
        g = np.zeros(len(q["y"]), bool)
        for am, a_s in cells:
            if test(am, a_s) and (abs(a_s - am) if a_s != am else am) == e:
                g |= (q["aMp"] == am) & (q["aS"] == a_s)
        row.append(np.mean(q["T"][g] == q["R"][g]) if g.sum() else np.nan)
    print(f"  {name:36s} " + " ".join(f"{v:5.2f}" for v in row))
for third in ("R",):
    coef = cell_fit(q, third)
    pred = np.zeros(len(te["y"]))
    for (am, a_s), c in coef.items():
        h = (te["aMp"] == am) & (te["aS"] == a_s)
        cols = [P(te["Mp"][h])] + ([] if am == a_s else [P(te["S"][h])]) + [P(te[third][h])]
        pred[h] = np.column_stack(cols) @ c[np.isfinite(c)]
    print(f"\n with R in place of T: variance left on seed 13: {((te['y'] - pred) ** 2).mean() / VAR_Y['normal']:.2%}")
    group_table(coef, "coefficients (the T+ row is R+)")
# both T and R, restricted to states where they differ
sub = q["T"] != q["R"]
print(f"\n states with T_t != R: {sub.mean():.1%}.  Per-cell fit y ~ A Mp+ + B S+ + C T+ + D R+ on those (seed 12),"
      " group averages of C and D:")
for name, test in GROUPS[:3]:
    rows = {"T+": [], "R+": []}
    for e in range(1, 9):
        cT, cR = [], []
        for am, a_s in cells:
            if not (test(am, a_s) and abs(a_s - am) == e):
                continue
            g = (q["aMp"] == am) & (q["aS"] == a_s) & sub
            if g.sum() < 200:
                continue
            c = np.linalg.lstsq(np.column_stack([P(q["Mp"][g]), P(q["S"][g]), P(q["T"][g]), P(q["R"][g])]), q["y"][g], rcond=None)[0]
            cT.append(c[2]); cR.append(c[3])
        rows["T+"].append(np.mean(cT) if cT else np.nan); rows["R+"].append(np.mean(cR) if cR else np.nan)
    for k, v in rows.items():
        print(f"  {name:36s} {k} " + " ".join(f"{x:6.2f}" for x in v))


# ---------------------------------------------------------------- 4. exact local derivatives
def grads(X, chunk=250_000):
    """dy/dx for every column of X (n, 10), gates held: forward-mode Jacobian of the final state."""
    out = np.empty(X.shape)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        h, J = np.zeros((len(x), 16)), np.zeros((len(x), 10, 16))
        for c in range(10):
            z = x[:, c, None] * w + h @ W.T
            G = z > 0
            J = (J @ W.T) * G[:, None, :]
            J[:, c, :] = G * w
            h = np.maximum(z, 0)
        out[i:i + chunk] = J[:, :, ORD] @ L
    return out


D = grads(te["X"])
col = lambda a: 9 - a
pick = lambda a: np.take_along_axis(D, col(a)[:, None].astype(int), 1)[:, 0]
dM, dS, dT, dR = pick(te["aMp"]), pick(te["aS"]), pick(te["top_age"][:, 2]), pick(te["aR"])
pos = (te["T"] > 0.1) & (te["S"] > 0.1) & (te["Mp"] > 0.1)
print(f"\n4. exact local derivatives on seed 13, states with M_(t-1), S_t, T_t > 0.1 ({pos.mean():.0%} of states):"
      " mean derivative | per-cell regression coefficient on the same states (group averages)")
coef = cell_fit(te, "T", pos)
for name, test in GROUPS:
    for lab, dv, j in (("Mp", dM, 0), ("S ", dS, 1), ("T ", dT, 2), ("R ", dR, None)):
        if name.startswith("diagonal") and lab == "S ":
            continue
        dm, rc = [], []
        for e in range(1, 9):
            g = np.zeros(len(te["y"]), bool); cs = []
            for am, a_s in cells:
                if test(am, a_s) and (abs(a_s - am) if a_s != am else am) == e:
                    g |= (te["aMp"] == am) & (te["aS"] == a_s)
                    if (am, a_s) in coef and j is not None:
                        cs.append(coef[am, a_s][j])
            g &= pos
            dm.append(dv[g].mean() if g.sum() > 200 else np.nan)
            rc.append(np.mean(cs) if cs else np.nan)
        print(f"  {name:36s} d/d{lab} " + " ".join(f"{v:6.2f}" for v in dm) + "   | regr " + " ".join(f"{v:6.2f}" for v in rc))
