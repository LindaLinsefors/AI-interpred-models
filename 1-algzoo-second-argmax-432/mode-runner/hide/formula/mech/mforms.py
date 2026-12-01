"""Model forms: functions of named parameters -> (A, B) on the cell grid [aMp, aS] (10 x 10).
A model is a dict: names (parameter names), start (values), f(p) -> (A, B), with p a dict name -> value.
Grid quantities: diag / after / before masks, e = age of the maximum at the event that made the pair,
m = steps since the event (0 on the diagonal)."""
import numpy as np

from mlib import AM, AS, LAM, OMEGA, configs, em, fit, mse, VAR_Y

C = configs()
DG, AF, BF = C["diag"], C["after"], C["before"]
E, MM = em()
RAD = np.pi / 180


def run(model, s_fit, s_val, label, show=True, **kw):
    names = model["names"]
    f = lambda th: model["f"](dict(zip(names, th)))
    th, mse_fit = fit(f, np.array(model["start"], float), s_fit, **kw)
    A, B = f(th)
    v = mse(s_val, A, B)
    if show:
        par = ", ".join(f"{n} {x:.4g}" for n, x in zip(names, th))
        exc = {k: (mse(s_val, A, B, g) * s_val["n"][g].sum() / s_val["n"].sum()) / VAR_Y for k, g in C.items()}
        print(f"{label:44s} {len(names):2d} par  val {v / VAR_Y:.3%}  (diag {exc['diag']:.2%}, after {exc['after']:.2%}, "
              f"before {exc['before']:.2%})\n      {par}")
    return th, v / VAR_Y, (A, B)


def cosg(p, w=None):
    """cos(omega e - psi); omega fixed at 42.75 deg unless the model has a parameter 'om'."""
    om = p.get("om", OMEGA) if w is None else w
    return np.cos(RAD * (om * E - p["psi"]))
