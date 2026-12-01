"""Numbers review of formula.md, part 2: refits on natural states (seed 1, 2,000,000, the fit set of user_form.py),
scored on the test set (seed 2) by the lack of fit of fdata.  Checks the numbers that formula.md takes from the
agents or states without a script:
  - values only, + negative parts and a constant ("gain 0.01 points"), one formula for all states (1.77, 5.31, 10.6%);
  - the mechanistic ladder 9.85 / 7.19 / 7.06 / 5.07 / 3.99 (agent's validation) on the test set;
  - the five fitted numbers of mech5 refitted on another seed; decay, e = 1 bump, young steps fitted freely;
  - a free frequency with and without the young and e = 1 terms; the cosine as a factor on the whole formula.

Run:  python -B r2_fits.py > r2_fits.txt      (about 2 minutes)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
FORM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FORM))
from fdata import VAR_Y, bench, data, lack          # noqa: E402

VAR = VAR_Y["normal"]
W = np.radians(42.75)
P = lambda a: np.maximum(a, 0)
N = lambda a: np.minimum(a, 0)


def parts(q, lam=0.9735, e0=2.84):
    diag = q["aS"] == q["aMp"]
    off = ~diag
    e = np.where(diag, q["aMp"], np.abs(q["aS"] - q["aMp"])).astype(float)
    a_new = np.minimum(q["aS"], q["aMp"])
    dec = np.where(off, lam ** np.maximum(a_new - 2, 0), 1.0)
    M, S = P(q["Mp"]), P(q["S"])
    yM = (q["aMp"] == 1) * M * off
    yS = ((q["aS"] <= 1) & (q["aS"] < q["aMp"])) * S
    e1 = (e == 1) & off
    return dict(diag=diag, off=off, e=e, dec=dec, M=M, S=S, yM=yM, yS=yS, e1=e1, gc=np.cos(W * (e - e0)))


def design(q, model, lam=0.9735, e0=2.84, om=None, kappa=None):
    p = parts(q, lam, e0)
    off, diag, dec, M, S, e = p["off"], p["diag"], p["dec"], p["M"], p["S"], p["e"]
    base_v = [off * M, off * S, diag * M]                                   # values only, no decay
    base_d = [off * dec * M, off * dec * S, diag * M]                       # values with the decay
    cosv = lambda g, d: off * d * g * S + diag * g * M                      # shared amplitude, S+ off and Mp+ on the diagonal
    step_tied = off * (dec * p["e1"] * S) - p["yM"] - p["yS"]             # young step and e = 1 bump, one number
    if model == "values":
        return np.column_stack(base_v)
    if model == "values+neg":
        return np.column_stack(base_v + [off * N(q["Mp"]), off * N(q["S"]), diag * N(q["Mp"])])
    if model == "values+const":
        return np.column_stack(base_v + [off * 1.0, diag * 1.0])
    if model == "values+neg+const":
        return np.column_stack(base_v + [off * N(q["Mp"]), off * N(q["S"]), diag * N(q["Mp"]), off * 1.0, diag * 1.0])
    if model == "single":
        return np.column_stack([M, S])
    if model == "L1 cos, no decay":
        return np.column_stack(base_v + [cosv(p["gc"], 1.0)])
    if model == "L2 decay + step (also at e=1), no cos":
        return np.column_stack(base_d + [step_tied])
    if model == "L2' young step only, no decay, no e=1":
        return np.column_stack(base_v + [-p["yM"] - p["yS"]])
    if model == "L3 decay + cos + young step, no e=1":
        return np.column_stack(base_d + [cosv(p["gc"], dec), -p["yM"] - p["yS"]])
    if model == "mech5":
        return np.column_stack(base_d + [cosv(p["gc"], dec), step_tied])
    if model == "mech5, free e=1 bump":
        return np.column_stack(base_d + [cosv(p["gc"], dec), -p["yM"] - p["yS"], off * dec * p["e1"] * S])
    if model == "mech5, own step for S (bump tied to the step of M)":
        return np.column_stack(base_d + [cosv(p["gc"], dec), off * dec * p["e1"] * S - p["yM"], -p["yS"]])
    if model == "mech5, own step for S, free bump":
        return np.column_stack(base_d + [cosv(p["gc"], dec), -p["yM"], -p["yS"], off * dec * p["e1"] * S])
    if model == "mech5, cos+sin at om":          # free phase and frequency
        return np.column_stack(base_d + [cosv(np.cos(om * e), dec), cosv(np.sin(om * e), dec), step_tied])
    if model == "no step, decay, cos+sin at om":
        return np.column_stack(base_d + [cosv(np.cos(om * e), dec), cosv(np.sin(om * e), dec)])
    if model == "no step, no decay, cos+sin at om":
        return np.column_stack(base_v + [cosv(np.cos(om * e), 1.0), cosv(np.sin(om * e), 1.0)])
    if model == "young step, no e=1, decay, cos+sin at om":
        return np.column_stack(base_d + [cosv(np.cos(om * e), dec), cosv(np.sin(om * e), dec), -p["yM"] - p["yS"]])
    if model == "whole factor":                  # (mech5 without the cosine) x (1 + kappa g)
        f = 1 + kappa * p["gc"]
        return np.column_stack([c * f for c in base_d + [step_tied]])
    raise ValueError(model)


d, b = data(2_000_000, 1), bench()
qd = {k: d[k] for k in ("Mp", "S", "aMp", "aS")}
qb = {k: b[k] for k in ("Mp", "S", "aMp", "aS")}
best = b["v_ages"].mean()


def fit(model, **kw):
    X = design(qd, model, **kw)
    G, r = X.T @ X, X.T @ d["y"]
    c = np.linalg.solve(G, r)
    mse_fit = ((d["y"] - X @ c) ** 2).mean() / VAR
    f = design(qb, model, **kw) @ c
    return c, mse_fit, (best + lack(f, b).mean()) / VAR


print(f"test set (seed 2): best possible {best / VAR:.3%};  best function of the two values {b['v_vals'].mean() / VAR:.3%}")
print("\n== values only and variants (fit seed 1, test seed 2) ==")
for m in ("values", "values+neg", "values+const", "values+neg+const", "single"):
    c, mf, left = fit(m)
    print(f"  {m:20s} {len(c)} par: test {left:.3%}  (fit {mf:.3%});  coefficients {np.round(c, 3)}")

print("\n== the mechanistic agent's ladder, refitted here (fit seed 1, test seed 2); decay 0.9735, peak 2.84 ==")
for m in ("values", "L1 cos, no decay", "L2' young step only, no decay, no e=1", "L2 decay + step (also at e=1), no cos",
          "L3 decay + cos + young step, no e=1", "mech5"):
    c, mf, left = fit(m)
    print(f"  {m:42s} {len(c)} par: test {left:.3%}  (fit {mf:.3%});  coefficients {np.round(c, 4)}")
c, mf, left = fit("mech5", lam=1.0)
print(f"  {'mech5 without the decay':42s} {len(c)} par: test {left:.3%}  (fit {mf:.3%});  coefficients {np.round(c, 4)}")

print("\n== mech5 with more freedom ==")
for m in ("mech5, free e=1 bump", "mech5, own step for S (bump tied to the step of M)", "mech5, own step for S, free bump"):
    c, mf, left = fit(m)
    print(f"  {m:52s} {len(c)} par: test {left:.3%}  (fit {mf:.3%});  coefficients {np.round(c, 3)}")
rows = []
for lam in np.arange(0.940, 1.0001, 0.0025):
    c, mf, left = fit("mech5", lam=lam)
    rows.append((lam, mf, left))
rows = np.array(rows)
i, j = rows[:, 1].argmin(), rows[:, 2].argmin()
print(f"  decay scanned 0.940..1.000: best on the fit set {rows[i, 0]:.4f} (fit {rows[i, 1]:.3%}); best on the test set {rows[j, 0]:.4f} "
      f"(test {rows[j, 2]:.3%});  at 0.9735 test {fit('mech5')[2]:.3%};  at 1.0 test {rows[-1, 2]:.3%}")
for e0 in (2.6, 2.7, 2.8, 2.84, 2.9, 3.0):
    c, mf, left = fit("mech5", e0=e0)
    print(f"  peak e0 = {e0:.2f}: fit {mf:.4%}, test {left:.4%}")

print("\n== free frequency: amplitude as cos + sin at om (free phase), om scanned; best om by the fit set ==")
oms = np.arange(30.0, 52.01, 0.25)
for m in ("mech5, cos+sin at om", "young step, no e=1, decay, cos+sin at om", "no step, decay, cos+sin at om", "no step, no decay, cos+sin at om"):
    res = np.array([fit(m, om=np.radians(o))[1:] for o in oms])
    k = res[:, 0].argmin()
    c, _, _ = fit(m, om=np.radians(oms[k]))
    G1, G2 = c[3], c[4]
    peak = np.degrees(np.arctan2(G2, G1)) / oms[k]
    print(f"  {m:42s}: best om {oms[k]:.2f} deg (fit {res[k, 0]:.3%}, test {res[k, 1]:.3%}; peak of the cosine at e = {peak:.2f});  "
          f"at 42.75: fit {res[np.argmin(abs(oms - 42.75)), 0]:.3%}")

print("\n== the cosine as a factor on the whole formula (mech5 without the cosine) x (1 + kappa cos(42.75 (e - e0))) ==")
res = []
for e0 in np.arange(2.0, 3.61, 0.1):
    Xd0, Xb0 = design(qd, "whole factor", e0=e0, kappa=0.0), design(qb, "whole factor", e0=e0, kappa=0.0)
    gd, gb = parts(qd, e0=e0)["gc"], parts(qb, e0=e0)["gc"]
    for kap in np.arange(0.0, 0.61, 0.02):
        Xd, Xb = Xd0 * (1 + kap * gd)[:, None], Xb0 * (1 + kap * gb)[:, None]
        c = np.linalg.solve(Xd.T @ Xd, Xd.T @ d["y"])
        mf = ((d["y"] - Xd @ c) ** 2).mean() / VAR
        left = (best + lack(Xb @ c, b).mean()) / VAR
        res.append((e0, kap, mf, left, *c))
res = np.array(res)
k = res[:, 2].argmin()
print(f"  best on the fit set: e0 {res[k, 0]:.2f}, kappa {res[k, 1]:.2f} (6 numbers): fit {res[k, 2]:.3%}, test {res[k, 3]:.3%};  coefficients {np.round(res[k, 4:], 3)}")
k2 = np.argmin(np.where(np.isclose(res[:, 0], 2.8) | np.isclose(res[:, 0], 2.9), res[:, 2], np.inf))
print(f"  with e0 near 2.84 (5 numbers): e0 {res[k2, 0]:.2f}, kappa {res[k2, 1]:.2f}: fit {res[k2, 2]:.3%}, test {res[k2, 3]:.3%}")
c, mf, left = fit("mech5")
print(f"  for comparison mech5 refitted (5 numbers): fit {mf:.3%}, test {left:.3%}")
