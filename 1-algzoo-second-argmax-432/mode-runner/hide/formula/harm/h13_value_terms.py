"""Do global value-nonlinear terms help on top of the age formulas?  The k = 7 formula of h12 (42.75 deg e) is refitted
jointly with one extra global term at a time: Mp-, S- (negative parts), S+^2/Mp+, a constant (not scale-equivariant).
Fit on 4,000,000 states (seeds 3, 13), validation on 4,000,000 (seeds 4, 14)."""
import numpy as np

from hlib import D_EIG, E1_, J_, N_, VAR_Y, Y_, cells, data, diag, e

W = np.radians(42.75)
P, Ng = (lambda a: np.maximum(a, 0)), (lambda a: np.minimum(a, 0))


def X7(q):
    c = cells(q); D = D_EIG[c]; Mp, S = P(q["Mp"]), P(q["S"]); n, j, e1, y_ = N_[c], J_[c], E1_[c], Y_[c]
    ce, se = np.cos(W * e[c]), np.sin(W * e[c])
    return np.column_stack([D * Mp * n, D * Mp * n * e1, -D * Mp * n * j, D * S, -D * S * y_, D * S * ce, D * S * se])


def extra(q):
    Mp, S = q["Mp"], q["S"]
    r = np.where(Mp > 0, P(S) ** 2 / np.where(Mp > 0, Mp, 1), 0)
    return {"Mp-": Ng(Mp), "S-": Ng(S), "S+^2/Mp+": r, "constant": np.ones(len(Mp))}


fit = [data(2_000_000, s) for s in (3, 13)]
val = [data(2_000_000, s) for s in (4, 14)]
cat = lambda ds, f: np.concatenate([f(d) for d in ds])
Xf, yf, Xv, yv = cat(fit, X7), cat(fit, lambda d: d["y"]), cat(val, X7), cat(val, lambda d: d["y"])
Ef, Ev = {k: cat(fit, lambda d, k=k: extra(d)[k]) for k in extra(fit[0])}, {k: cat(val, lambda d, k=k: extra(d)[k]) for k in extra(val[0])}
for name in [None] + list(Ef):
    A, Av = (Xf, Xv) if name is None else (np.column_stack([Xf, Ef[name]]), np.column_stack([Xv, Ev[name]]))
    th = np.linalg.lstsq(A, yf, rcond=None)[0]
    print(f"k = 7 formula {'' if name is None else '+ ' + name:14s} validation left {np.mean((yv - Av @ th) ** 2) / VAR_Y:.4%}"
          + ("" if name is None else f"   coefficient {th[-1]:+.3f}"))
A, Av = np.column_stack([Xf] + list(Ef.values())), np.column_stack([Xv] + list(Ev.values()))
th = np.linalg.lstsq(A, yf, rcond=None)[0]
print(f"k = 7 formula + all four      validation left {np.mean((yv - Av @ th) ** 2) / VAR_Y:.4%}   coefficients {np.round(th[-4:], 3)}")
