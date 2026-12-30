"""Runner, 2026-12-30 (angles). Do the four parts line up with groups of MODES in the other networks, as they do in ours?
python -B o20_modes_others.py <part> <parts>     (local, about 1 s per network)     summary: o20_summary.py

Per network (the 68 of o19 + ours): modes of W restricted to the neurons that are on in calm states (real modes, complex pairs).  Each mode is given to one of the four parts
(values, pointer, list, newest) by coordinate ascent (start: the job it does best alone; then change one mode at a time while the score improves).
Score = mean over the five jobs of (share done by the right part - largest share done by a wrong part), clipped to [0, 1] each.  Jobs and pairs as in cutlib.py.
Control: the same procedure with random directions (in the metric in which the states are round), cut into blocks of the same sizes as the modes; best of 3.
Guess: modes pass (every job >= 0.9 by the right part, < 0.1 by any other) in at least 40% of the networks, random directions in under 5%; and the pointer is one complex pair in most."""
import json
import sys

import numpy as np

from nets import HERE, load

part, parts = int(sys.argv[1]), int(sys.argv[2]); P = load(); T = 9; nets = [0] + sorted({r["net"] for r in json.loads((HERE / "o19_cuts.json").read_text(encoding="utf-8")) if r["net"]}); res = []


def data(w, W, U, sd, n, o=None):
    rng = np.random.default_rng(sd); X = rng.standard_normal((25_000, T)); X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]
    z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); base = (S > .2) & (np.maximum(m, s) <= T - 3)

    def run(X):
        h = np.zeros((N, 16))
        for t in range(T):
            h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
        return h

    def sw(a, b):
        Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y
    Y2 = X.copy(); Y2[R, m] = 1.25; X6, Y6 = X.copy(), X.copy(); X6[:, 8] = rng.random(N) * .9 * S; Y6[:, 8] = rng.random(N) * .9 * S; hA = run(X)
    if o is None:
        on = (hA[base] > 1e-6).mean(0); o = np.flatnonzero(on > .15); th = -(hA[base] @ W.T) / np.where(w == 0, 1, w); rd = w ** 2 / (w ** 2 + (hA @ W.T).var(0)) > .05; e = np.where(rd & (w > 0), np.sqrt(((th - 1) ** 2).mean(0)), 9); o = (o, int(e.argmin()))
    off = np.setdiff1d(np.arange(16), o[0]); out = []
    for A, Y, nB, tB in ((hA, Y2, s, m), (hA, sw(m, s), m, s), (hA, sw(s, low), low, m), (run(X6), Y6, s, m)):
        B = run(Y); k = np.flatnonzero(base & (A[:, off].sum(1) + B[:, off].sum(1) < 1e-6))[:n]; out.append((A[k][:, o[0]], (B - A)[k][:, o[0]], nB[k] + 1, tB[k]))
    return out, o


for j in nets[part::parts]:
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; D, (o, d) = data(w, W, U, 300 + j, 2500); D2, _ = data(w, W, U, 900 + j, 2500, (o, d)); Wo, Uo = W[:, o], U[:, o]
    now = lambda h: (h @ Uo.T)[:, 1:].argmax(1) + 1; then = lambda h: (np.maximum(h @ Wo.T + 1.5 * w, 0) @ U.T).argmax(1); xmax = lambda h: -(h @ Wo[d]) / w[d]; new = lambda h: (lambda s: (s[:, 8] - s[:, 9]) / 61.8)(np.maximum(h @ Wo.T, 0) @ U.T)
    reg = lambda a, b, v: ((v - a) * (b - a)).sum() / ((b - a) ** 2).sum()

    def jobs(Q, D):                                                      # Q: 4 projections -> 5 x 4 table (job x part)
        M = np.zeros((5, 4))
        for g in range(4):
            mix = [a + dl @ Q[g].T for a, dl, _, _ in D]; M[0, g] = reg(xmax(D[0][0]), xmax(D[0][0] + D[0][1]), xmax(mix[0])); M[1, g] = np.mean(then(mix[1]) == D[1][3]); M[2, g] = np.mean(now(mix[1]) == D[1][2]); M[3, g] = np.mean(now(mix[2]) == D[2][2]); M[4, g] = reg(new(D[3][0]), new(D[3][0] + D[3][1]), new(mix[3]))
        return M
    RIGHT = [0, 1, 2, 2, 3]; own = lambda M: np.array([M[i, RIGHT[i]] for i in range(5)]); oth = lambda M: np.array([np.abs(np.delete(M[i], RIGHT[i])).max() for i in range(5)]); score = lambda M: np.mean(np.clip(1 - abs(1 - own(M)), 0, 1) - np.clip(oth(M), 0, 1)); ok = lambda M: bool(own(M).min() >= .9 and own(M).max() < 1.15 and oth(M).max() < .1)

    def assign(blocks, D):
        one = [jobs([b] * 4, D)[:, 0] for b in blocks]; a = [int(np.argmax([o1[0], o1[1], (o1[2] + o1[3]) / 2, o1[4]])) for o1 in one]; Q = lambda a: [sum((b for b, q in zip(blocks, a) if q == g), np.zeros((len(o), len(o)))) for g in range(4)]; best = score(jobs(Q(a), D))
        for _ in range(3):
            old = best
            for i in range(len(blocks)):
                for g in range(4):
                    if g != a[i]:
                        b = a[:i] + [g] + a[i + 1:]; v = score(jobs(Q(b), D))
                        if v > best + 1e-4:
                            a, best = b, v
            if best <= old + 1e-4:
                break
        return a, Q(a)
    lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); idx = [i for i in np.argsort(-abs(lam)) if lam[i].imag >= -1e-9]; blocks = [((V[:, [i]] @ L[[i]]) * (2 if abs(lam[i].imag) > 1e-9 else 1)).real for i in idx]; size = [2 if abs(lam[i].imag) > 1e-9 else 1 for i in idx]
    a, Q = assign(blocks, D); M = jobs(Q, D2); H = D[1][0]; C = H.T @ H / len(H); ev, E = np.linalg.eigh(C); ev = np.maximum(ev, ev.max() * 1e-7); root, iroot = (E * ev ** .5) @ E.T, (E * ev ** -.5) @ E.T; rng = np.random.default_rng(j); ctrl = []
    for _ in range(3):
        G = np.linalg.qr(rng.standard_normal((len(o), len(o))))[0]; at = np.r_[0, np.cumsum(size)]; bl = [root @ G[:, at[i]:at[i + 1]] @ G[:, at[i]:at[i + 1]].T @ iroot for i in range(len(size))]; a2, Q2 = assign(bl, D); M2 = jobs(Q2, D2); ctrl.append((float(score(M2)), ok(M2), own(M2).round(3).tolist()))
    res.append(dict(net=int(j), acc=float(P["acc"][j]), n=len(o), score=float(score(M)), ok=ok(M), own=own(M).round(3).tolist(), oth=oth(M).round(3).tolist(), modes=[[int(g), int(z), round(float(abs(lam[i])), 3), round(float(np.degrees(np.angle(lam[i]))), 1)] for g, z, i in zip(a, size, idx)], ctrl=ctrl))
    (HERE / f"o20_part{part}.json").write_text(json.dumps(res), encoding="utf-8"); print(j, round(res[-1]["score"], 2), res[-1]["ok"], res[-1]["own"], [round(c[0], 2) for c in ctrl], flush=True)
