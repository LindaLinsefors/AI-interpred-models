"""Two recomputations for the numbers review of report.md (own code, weights from the .npz only).

1. Step t = 2: V(four values, t = 2) and Var(y at t = 2).  Given the four values and t = 2 the fresh states are:
   new maximum / new runner-up: (x_0, x_1) in either order, x_2 fixed  ->  Var = (y - y_swapped)^2 / 4 exactly;
   below: either order, and x_2 drawn anew below S_1                    ->  K fresh states, unbiased variance.
2. Linear fits of y on positive parts over the population (t uniform on 2..9), and the case shares.

Run:  python -B check_t2_and_fits.py > check_t2_and_fits.txt      (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
d = np.load(ROOT / "reverse-engineered-networks" / "1-algzoo-second-argmax-432" / "code" / "m16_10_weights.npz")
w, W = d["W_ih"][:, 0].astype(float), d["W_hh"].astype(float)
O = [n for n in range(16) if n not in (4, 5, 9)]
lam, V = np.linalg.eig(W[np.ix_(O, O)])
k = np.argsort(-np.abs(lam))[1]
L = (np.linalg.inv(V)[k] / (np.linalg.inv(V)[k] @ W[O, 4])).real / w[4]


def y_of(X):
    """y = zeta_runner / w_4 after the inputs in the columns of X (zeros in front do nothing)."""
    h = np.zeros((len(X), 16))
    for c in range(X.shape[1]):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    return h[:, O] @ L


rng = np.random.default_rng(20261125)

# ---- 1. t = 2
for rep in range(3):
    n, K = 4_000_000, 8
    x = rng.standard_normal((n, 3))
    y = y_of(x)
    Mp, Sp = x[:, :2].max(1), x[:, :2].min(1)
    case = (x[:, 2] > Sp).astype(int) + (x[:, 2] > Mp)
    v = (y - y_of(x[:, [1, 0, 2]])) ** 2 / 4                         # exact for case 1, 2
    b = np.flatnonzero(case == 0)
    Xf = np.repeat(x[b][:, None], K, 1)                              # (nb, K, 3)
    swap = rng.random((len(b), K)) < 0.5
    Xf[..., 0], Xf[..., 1] = np.where(swap, Xf[..., 1], Xf[..., 0]), np.where(swap, Xf[..., 0], Xf[..., 1])
    Xf[..., 2] = ndtri(rng.random((len(b), K)) * ndtr(Sp[b])[:, None])
    v[b] = y_of(Xf.reshape(-1, 3)).reshape(len(b), K).var(1, ddof=1)
    se = v.std() / np.sqrt(n)
    print(f"t = 2, run {rep}: Var(y) = {y.var():.4f};  V(four values, t = 2) = {v.mean():.4f} +- {se:.4f};  ratio {v.mean() / y.var():.4f};"
          f"  by case below / new runner-up / new maximum: " + " / ".join(f"{v[case == c].mean():.4f}" for c in range(3)))

# ---- 2. population fits
n = 8_000_000
t = rng.integers(2, 10, n)
age = 9 - np.arange(10)
X = np.where(age <= t[:, None], rng.standard_normal((n, 10)), 0.0)
y = np.concatenate([y_of(X[i:i + 1_000_000]) for i in range(0, n, 1_000_000)])
win = np.where(age <= t[:, None], X, -np.inf)
pre = win.copy(); pre[:, 9] = -np.inf
top, ptop = -np.sort(-win, 1)[:, :2], -np.sort(-pre, 1)[:, :2]
M, S, Mp, Sp = top[:, 0], top[:, 1], ptop[:, 0], ptop[:, 1]
case = (X[:, 9] > Sp).astype(int) + (X[:, 9] > Mp)
print(f"\npopulation, {n:,} states: mean y {y.mean():.4f}, Var(y) {y.var():.4f}, sd {y.std():.4f};  shares of the cases {np.round(np.bincount(case) / n, 4)}"
      f" (exact {1 - 2 * np.mean(1 / np.arange(3, 11)):.5f}, {np.mean(1 / np.arange(3, 11)):.5f});  share S_(t-1) > 0: {(Sp > 0).mean():.4f}")
print("Var(y) by step t = 2..9: " + ", ".join(f"{y[t == s].var():.3f}" for s in range(2, 10)))
p = lambda a: np.maximum(a, 0)
for name, cols in (("Mp+, Sp+, S+", [p(Mp), p(Sp), p(S)]), ("Mp+, Sp+, M+, S+", [p(Mp), p(Sp), p(M), p(S)]),
                   ("Mp+, Sp+", [p(Mp), p(Sp)]), ("M+, S+", [p(M), p(S)]), ("Mp+, S+", [p(Mp), p(S)])):
    Z = np.column_stack(cols)
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    print(f"  y ~ {name}: coefficients {np.round(b, 3)}, centred R2 {1 - ((y - Z @ b) ** 2).mean() / y.var():.4f}")
