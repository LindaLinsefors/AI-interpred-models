"""Exploration: coefficients of M_{t-1}+ and S_t+ as functions of the two ages, built from cos/sin(omega e).

e = |aS - aMp| (the age of the maximum when the runner-up arrived, or the age of the old maximum when it was
overtaken), m = min(aS, aMp) (steps since the later of the two arrivals).  Configurations: diag (aS = aMp,
x_t is a new maximum), after (aS < aMp), before (aS > aMp).  All models are linear in their parameters.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata import bench, data, lack, report     # noqa: E402

P = lambda a: np.maximum(a, 0)
d, b = data(2_000_000, 1), bench()


def parts(q, omega_deg=42.75):
    w = np.radians(omega_deg)
    e, m = np.abs(q["aS"] - q["aMp"]), np.minimum(q["aS"], q["aMp"])
    return dict(Mp=P(q["Mp"]), S=P(q["S"]), e=e, m=m, c=np.cos(w * e), s=np.sin(w * e), c2=np.cos(2 * w * e), s2=np.sin(2 * w * e),
                diag=q["aS"] == q["aMp"], after=q["aS"] < q["aMp"], before=q["aS"] > q["aMp"])


def design(q, model, omega_deg=42.75, rho=1.0):
    p = parts(q, omega_deg)
    one = np.ones(len(p["Mp"]))
    H1 = [one, p["c"], p["s"]]
    H2 = H1 + [p["c2"], p["s2"]]
    cols = []
    add = lambda val, basis, mask: cols.extend(val * f * mask for f in basis)
    if model == "harm1":                                      # one shape for both configurations
        add(p["Mp"], H1, p["diag"]); add(p["Mp"], [one], ~p["diag"]); add(p["S"], H1, ~p["diag"])
    elif model in ("harm1_split", "harm1_split_young", "harm1_split_young_decay", "harm1_split_young_decay_A", "harm2_split_young_decay_A"):
        H = H2 if model.startswith("harm2") else H1
        add(p["Mp"], H, p["diag"])
        for conf in ("after", "before"):
            g = p[conf]
            decay = np.where(p["m"] >= 2, rho ** (p["m"] - 2), 1.0) if "decay" in model else one
            add(p["Mp"], H if model.endswith("_A") else [one], g)
            add(p["S"] * decay, H, g)
            if "young" in model:                              # the steps before neuron 5's pulse has reached the coordinate
                for mm in ((0, 1) if conf == "after" else (1,)):
                    y_ = g & (p["m"] == mm)
                    add(p["Mp"], [one], y_); add(p["S"], H1, y_)
    return np.column_stack(cols)


def fit_eval(model, omega_deg=42.75, rho=1.0, show=False):
    X = design(d, model, omega_deg, rho)
    coef = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    f = design(b, model, omega_deg, rho) @ coef
    if show:
        report(f, b, f"{model}: {X.shape[1]} parameters, omega = {omega_deg} deg, rho = {rho}")
    return lack(f, b).mean(), X.shape[1], coef


for model in ("harm1", "harm1_split", "harm1_split_young"):
    fit_eval(model, show=True)
for rho in (1.0, 0.99, 0.98, 0.97, 0.96):
    L, k, _ = fit_eval("harm1_split_young_decay", rho=rho)
    print(f"harm1_split_young_decay, rho = {rho}: lack {L:.4f}, {k} parameters")
fit_eval("harm1_split_young_decay", rho=0.98, show=True)
fit_eval("harm1_split_young_decay_A", rho=0.98, show=True)
fit_eval("harm2_split_young_decay_A", rho=0.98, show=True)
print("\nscan of omega (model harm1_split_young_decay_A, rho = 0.98): lack of fit")
for om in (30, 35, 38, 40, 42.75, 45, 48, 52, 60):
    print(f"  omega = {om:5.2f} deg: {fit_eval('harm1_split_young_decay_A', om, 0.98)[0]:.4f}")
