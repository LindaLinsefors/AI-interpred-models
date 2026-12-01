"""Sceptic reviewer's own implementation (does not import the lead's scripts).

y = zeta_runner / w_4 for states stored right-aligned: column 9 of X is x_t, column 9 - a is the input
of age a, columns of ages above t are zero (h_t(x_0..x_t) = h_9(0, .., 0, x_0..x_t)).

sample_four(): fresh states given the four values (M_{t-1}, S_{t-1}, M_t, S_t), optionally given t and
a class of the pair of ages (age of M_{t-1}, age of S_{t-1}); ages are counted back from t, so both
lie in 1..t.  Given the four values and t every ordered pair of different ages is equally likely, the
other t - 2 earlier inputs are iid below S_{t-1}, and x_t is fixed unless it is below S_{t-1}.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
d = np.load(ROOT / "reverse-engineered-networks" / "1-algzoo-second-argmax-432" / "code" / "m16_10_weights.npz")
w, W = d["W_ih"][:, 0].astype(float), d["W_hh"].astype(float)
NP_ = [n for n in range(16) if n not in (4, 5, 9)]                    # the 13 non-pulse neurons
A = W[np.ix_(NP_, NP_)]
lam, V = np.linalg.eig(A)
k = int(np.argmin(np.abs(lam - 0.9735)))
assert abs(lam[k].imag) < 1e-12 and abs(lam[k].real - 0.9735) < 1e-3
l = np.real(np.linalg.inv(V)[k])
l = l / (l @ W[NP_, 4])                                               # l^T W[non-pulse, 4] = 1
L = l / w[4]                                                          # y = h[non-pulse] @ L
PAIRS = np.array([(a, b) for a in range(1, 10) for b in range(1, 10) if a != b])   # (age of M', age of S')


def states(X, chunk=1_000_000):
    """Final hidden state for every row of X (B, 10)."""
    out = np.empty((len(X), 16))
    for i in range(0, len(X), chunk):
        h = np.zeros((len(X[i:i + chunk]), 16))
        for c in range(10):
            h = np.maximum(X[i:i + chunk, c, None] * w + h @ W.T, 0)
        out[i:i + chunk] = h
    return out


def y_of(X):
    return states(X)[:, NP_] @ L


def natural(rng, n):
    """n natural states: t uniform on 2..9, inputs iid N(0,1).  Returns a dict of their quantities."""
    t = rng.integers(2, 10, n)
    X = np.where(9 - np.arange(10) <= t[:, None], rng.standard_normal((n, 10)), 0.0)
    return describe(X, t)


def describe(X, t):
    age = 9 - np.arange(10)
    win = np.where(age <= t[:, None], X, -np.inf)
    pre = win.copy(); pre[:, 9] = -np.inf
    o = np.argsort(-pre, 1)
    r = np.arange(len(X))
    s = dict(X=X, t=t, x=X[:, 9], Mp=pre[r, o[:, 0]], Sp=pre[r, o[:, 1]], aM=9 - o[:, 0], aS=9 - o[:, 1])
    srt = np.sort(win, 1)
    s["M"], s["S"] = srt[:, -1], srt[:, -2]
    s["case"] = (s["x"] > s["Sp"]).astype(int) + (s["x"] > s["Mp"])   # 0 below, 1 new runner-up, 2 new maximum
    return s


def sample_four(rng, s, K, fix_t=True, cls=None):
    """K fresh states per state of s given its four values (and t if fix_t, and the class cls(aM, aS, t) of its ages).

    cls: function of integer arrays (aM, aS, t) -> class label; the fresh pair of ages is uniform over the
    pairs with the same label as the state's own pair.  Without fix_t, t is drawn with
    P(t) ~ (number of allowed pairs at t) F(S')^(t-2); cls must then not depend on t.
    Returns X (n, K, 10), t (n, K), aM (n, K), aS (n, K)."""
    n = len(s["t"])
    F = ndtr(s["Sp"])
    own = None if cls is None else cls(s["aM"], s["aS"], s["t"])
    TT = np.arange(2, 10)
    # allowed[n, t, pair]
    ok = (PAIRS.max(1)[None, :] <= TT[:, None])[None].repeat(n, 0)                     # (n, 8, 72)
    if cls is not None:
        lab = np.stack([cls(PAIRS[None, :, 0], PAIRS[None, :, 1], np.full((n, 1), t)) * np.ones((n, len(PAIRS)), int)
                        for t in TT], 1)
        ok &= lab == own[:, None, None]
    wt = ok * (F[:, None] ** (TT - 2))[:, :, None]                                     # weight of (t, pair)
    if fix_t:
        wt = wt * (TT[None, :] == s["t"][:, None])[:, :, None]
    c = np.cumsum(wt.reshape(n, -1), 1)
    u = rng.random((n, K)) * c[:, -1:]
    idx = np.minimum((u[..., None] >= c[:, None, :]).sum(-1), c.shape[1] - 1)
    t = TT[idx // len(PAIRS)]
    aM, aS = PAIRS[idx % len(PAIRS)].transpose(2, 0, 1)
    X = ndtri(rng.random((n, K, 10)) * F[:, None, None])                               # all inputs below S'
    X[(9 - np.arange(10)) > t[..., None]] = 0
    rep = lambda v: np.repeat(v[:, None], K, 1)
    np.put_along_axis(X, 9 - aM[..., None], rep(s["Mp"])[..., None], -1)
    np.put_along_axis(X, 9 - aS[..., None], rep(s["Sp"])[..., None], -1)
    X[..., 9] = np.where(rep(s["case"] > 0), rep(s["x"]), X[..., 9])
    return X, t, aM, aS


def V_of(rng, s, K, block=20_000, **opts):
    """Per group: mean and unbiased variance of y among K fresh states."""
    m, v = [], []
    for i in range(0, len(s["t"]), block):
        sb = {key: a[i:i + block] for key, a in s.items()}
        X, t, aM, aS = sample_four(rng, sb, K, **opts)
        y = y_of(X.reshape(-1, 10)).reshape(t.shape)
        m.append(y.mean(1)); v.append(y.var(1, ddof=1))
    return np.concatenate(m), np.concatenate(v)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    s = natural(rng, 200_000)
    y = y_of(s["X"])
    print(f"eigenvalue {lam[k].real:.6f}; w4 = {w[4]:.4f}; natural: mean y {y.mean():.4f}, var {y.var():.4f}")
    X, t, aM, aS = sample_four(rng, {key: a[:20_000] for key, a in s.items()}, 4)
    dd = describe(X.reshape(-1, 10), t.ravel())
    for key in ("Mp", "Sp", "M", "S", "t"):
        print(f"fixed {key}: largest change {np.abs(dd[key].reshape(t.shape) - s[key][:20_000, None]).max():.1e}")
    print("ages recomputed equal the drawn ones:", np.array_equal(dd["aM"], aM.ravel()), np.array_equal(dd["aS"], aS.ravel()))
