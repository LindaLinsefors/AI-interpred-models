"""V(four values) by exact resampling, written anew, for N(0,1) and Unif(-1,1) inputs.

No independent agent measured the uniform value (8.8% in report.md, sections 1, 5, 6), so this does.
Given (M', S', M, S) = (M_{t-1}, S_{t-1}, M_t, S_t), with F the cdf of one input:
  P(t) ~ t (t-1) F(S')^(t-2) on t = 2..9;  M', S' at two different uniform places of x_0..x_{t-1};
  the other t-2 inputs iid below S';  x_t = M (new maximum), S (new runner-up) or one more input below S'.

Run:  python -B check_four_uniform.py > check_four_uniform.txt      (about 1 min)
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
TT = np.arange(2, 10)
DIST = {"normal": (lambda r, s: r.standard_normal(s), ndtr, ndtri),
        "uniform": (lambda r, s: r.uniform(-1, 1, s), lambda c: (c + 1) / 2, lambda u: 2 * u - 1)}


def y_of(X):
    h = np.zeros((len(X), 16))
    for c in range(X.shape[1]):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    return h[:, O] @ L


def right_aligned(rng, draw, n):
    """n states: t uniform on 2..9, x_0..x_t in the last t+1 columns, zeros in front."""
    t = rng.integers(2, 10, n)
    X = np.where(np.arange(10) >= 9 - t[:, None], draw(rng, (n, 10)), 0.0)
    return X, t


for dist, (draw, cdf, ppf) in DIST.items():
    rng = np.random.default_rng(777)
    Xn, _ = right_aligned(rng, draw, 4_000_000)
    var = np.concatenate([y_of(Xn[i:i + 1_000_000]) for i in range(0, len(Xn), 1_000_000)]).var()
    G, K, vs = 400_000, 16, []
    for i in range(0, G, 50_000):
        X, t = right_aligned(rng, draw, 50_000)
        n = len(X)
        pre = np.where(np.arange(10) >= 9 - t[:, None], X, -np.inf); pre[:, 9] = -np.inf
        srt = np.sort(pre, 1)
        Mp, Sp, x = srt[:, -1], srt[:, -2], X[:, 9]
        case = (x > Sp).astype(int) + (x > Mp)
        # fresh steps
        c = np.cumsum(TT * (TT - 1) * cdf(Sp)[:, None] ** (TT - 2), 1)
        tf = 2 + (rng.random((n, K, 1)) * c[:, None, -1:] >= c[:, None, :]).sum(-1)
        # fresh inputs: all below S', then the two places, then x_t
        F = ppf(rng.random((n, K, 10)) * cdf(Sp)[:, None, None])
        F[np.arange(10) < 9 - tf[..., None]] = 0.0
        a = (rng.random((n, K)) * tf).astype(int)                    # place of M' among the tf prefix columns
        b = (rng.random((n, K)) * (tf - 1)).astype(int); b += b >= a
        np.put_along_axis(F, (9 - tf + a)[..., None], np.broadcast_to(Mp[:, None, None], (n, K, 1)), -1)
        np.put_along_axis(F, (9 - tf + b)[..., None], np.broadcast_to(Sp[:, None, None], (n, K, 1)), -1)
        F[..., 9] = np.where((case > 0)[:, None], x[:, None], F[..., 9])
        # the four values of every fresh state equal the given ones
        fp = np.where(np.arange(10) >= 9 - tf[..., None], F, -np.inf); fp[..., 9] = -np.inf
        fs, fw = np.sort(fp, -1), np.sort(np.where(np.arange(10) >= 9 - tf[..., None], F, -np.inf), -1)
        win = np.sort(np.where(np.arange(10) >= 9 - t[:, None], X, -np.inf), 1)
        assert np.array_equal(fs[..., -1], np.broadcast_to(Mp[:, None], (n, K))) and np.array_equal(fs[..., -2], np.broadcast_to(Sp[:, None], (n, K)))
        assert np.array_equal(fw[..., -1], np.broadcast_to(win[:, -1:], (n, K))) and np.array_equal(fw[..., -2], np.broadcast_to(win[:, -2:-1], (n, K)))
        vs.append(y_of(F.reshape(-1, 10)).reshape(n, K).var(1, ddof=1))
    v = np.concatenate(vs)
    print(f"{dist}: Var(y) = {var:.4f};  V(four values) = {v.mean():.4f} +- {v.std() / np.sqrt(G):.4f};  variance left {v.mean() / var:.4f} +- {v.std() / np.sqrt(G) / var:.4f}")
