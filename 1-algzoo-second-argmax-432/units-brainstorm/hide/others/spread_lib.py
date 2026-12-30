"""Runner, 2026-12-30.  measure(w, W, U): how a network of this kind hides the maximum.  Comparators by function (o23): on in calm states, switched off by a next input of 1.3 M, negative input weight.
half = half the distance between their highest and lowest threshold after a single 1 and a zeros, mean over a = 2..8, in leads (a = 1 left out: right after a new maximum two sit at M and two at S in every design);
G = largest read weight: (U[9-a, n] - U[9, n]) |w_n| / points per input unit (adds up to about 1 over the comparators);  dip = how far the ceiling at a maximum 2..8 steps old lies below M for a lone 1 (1 = down to S)."""
import numpy as np

_r = np.random.default_rng(23); _Y = _r.standard_normal((8_000, 8)); _Y = _Y[_Y.max(1) > .3]; _Y /= _Y.max(1, keepdims=True); _od = np.argsort(-_Y, 1); _k = (_Y[np.arange(len(_Y)), _od[:, 1]] > .2) & (_od[:, :2].max(1) <= 5)
_X = _r.standard_normal((40_000, 10)); _y = np.argsort(-_X, 1)[:, 1]


def run(w, W, X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t:t + 1] * w + h @ W.T, 0)
    return h


def accuracy(w, W, U, eps=0., draws=1, seed=0):
    r = np.random.default_rng(seed); a = []
    for _ in range(draws if eps else 1):
        q = [v * (1 + eps * r.standard_normal(v.shape)) for v in (w, W, U)]; a.append(np.mean((run(q[0], q[1], _X) @ q[2].T).argmax(1) == _y))
    return float(np.mean(a))


def balance(w, W, U, rounds=200):
    """Rescale each neuron (changes no answer) so that its incoming and outgoing weights have the same length."""
    w, W, U = w.copy(), W.copy(), U.copy()
    for _ in range(rounds):
        o = ~np.eye(16, dtype=bool); c = ((U ** 2).sum(0) + (W ** 2 * o).sum(0)) / np.maximum(w ** 2 + (W ** 2 * o).sum(1), 1e-30); c = np.clip(c, 1e-6, 1e6) ** .125; w, W, U = w * c, W * c[:, None] / c[None], U / c[None]
    return w, W, U


def measure(w, W, U):
    step = lambda h, x: np.maximum(x * w + h @ W.T, 0); h = run(w, W, _Y); a0, a1 = step(h, 0.)[_k] > 1e-6, step(h, 1.3)[_k] > 1e-6
    C = np.flatnonzero((a0.mean(0) > .15) & ((a0 & ~a1).sum(0) > .7 * np.maximum(a0.sum(0), 1)) & (w < 0)); g, g2 = step(h, 0.), step(h, .02); unit = np.median((((g2 - g) @ U[9]) - ((g2 - g) @ U[1:8].T).mean(1))[_k]) / .02
    if len(C) < 2:
        return dict(n=len(C), half=np.nan, G=np.nan, sumG=np.nan, dip=np.nan)
    s = step(np.zeros((1, 16)), 1.); p = []
    for a in range(1, 9):
        s = step(s, 0.) if a > 1 else s; p.append(-(s @ W.T)[0][C] / w[C])
    p = np.array(p); G = (U[1:9] - U[9])[::-1][:, C] * np.abs(w[C]) / unit                 # G[a-1]: place a steps old when the scores are read
    ceil = (G * np.maximum(p, 0)).sum(1)[1:]                                               # row j: next input 0 arrives when the 1 is j + 1 steps old, and is then read at that age
    return dict(n=len(C), half=float(np.mean(p[1:].max(1) - p[1:].min(1)) / 2), G=float(np.abs(G).max()), sumG=float(np.median(G.sum(1))), dip=float(1 - np.mean(ceil)))
