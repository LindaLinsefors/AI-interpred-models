"""Model fitting on the per-cell statistics: a model maps a parameter vector to cell coefficients W (100, 2) for
the features (Mp+, S+).  On the diagonal (aS = aMp) the two features are equal, so only the sum of the two
coefficients matters there.
"""
import numpy as np
from scipy.optimize import least_squares

from cstats import CV, left, resid

DEG = np.pi / 180


class Model:
    def __init__(self, name, names, x0, fn, lo=None, hi=None):
        self.name, self.names, self.x0, self.fn = name, list(names), np.asarray(x0, float), fn
        self.lo = -np.inf * np.ones(len(x0)) if lo is None else np.asarray(lo, float)
        self.hi = np.inf * np.ones(len(x0)) if hi is None else np.asarray(hi, float)

    def W(self, th):
        return self.fn(dict(zip(self.names, th)))

    def fit(self, st, x0=None, starts=None):
        best = None
        for s in ([x0 if x0 is not None else self.x0] if starts is None else starts):
            r = least_squares(lambda th: resid(self.W(th), st), np.clip(s, self.lo + 1e-9, self.hi - 1e-9),
                              bounds=(self.lo, self.hi), x_scale="jac", method="trf")
            if best is None or r.cost < best.cost:
                best = r
        self.th = best.x
        return best.x


def run(model, st_fit, st_val, st_bench=None, starts=None, show=True):
    th = model.fit(st_fit, starts=starts)
    W = model.W(th)
    out = dict(k=len(th), fit=left(W, st_fit), val=left(W, st_val), th=th)
    if st_bench is not None:
        out["bench"] = left(W, st_bench)
    if show:
        par = ", ".join(f"{n}={v:.4g}" for n, v in zip(model.names, th))
        print(f"{model.name:55s} k={len(th):2d}  fit {out['fit']:.4%}  val {out['val']:.4%}"
              + (f"  bench {out['bench']:.4%}" if st_bench is not None else "") + f"\n      {par}", flush=True)
    return out


# ---- building blocks
E, M_, D = CV["e"].astype(float), CV["m"].astype(float), CV["d"].astype(float)
DIAG, AFTER, BEFORE = CV["diag"], CV["after"], CV["before"]
AMPc, ASc = CV["aMp"].astype(float), CV["aS"].astype(float)


def W2(A, B):
    return np.column_stack([np.broadcast_to(A, (100,)), np.broadcast_to(B, (100,))]).astype(float)
