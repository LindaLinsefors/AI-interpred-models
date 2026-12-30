"""Runner, 2026-12-30 (angle 'Other networks'). Step 12: does a part of the state hold ONLY the runner-up's place, and the rest the maximum's place?   python -B o12_homes.py

Pairs of histories (8 inputs) with the same values in other places: B = A permuted, so that the maximum's and the runner-up's places both change and the four places are
all different.  Both states quiet (S > 0.2 M, top two at least 2 steps old, no pulse).  Swap a subset G of parts from B into A, then
    now:   which input is on top                        (B's runner-up = G carries the runner-up's place)
    then:  a new maximum 1.5 M arrives; which is on top (A's maximum  = G does not carry the maximum's place)
A subset is a HOME of the runner-up's place if both happen: score = share of pairs in which both happen.  All subsets are tried: parts = the 13 non-pulse neurons
(8192 subsets), or, for our network, its nine modes (512 subsets).  Ceiling: the network's own rate on A and B.  Chosen on one half of the pairs, scored on the other.
Guess: net 574 by neurons 0.8 or more; ours by modes 0.8 with {short, 2nd, 3rd, alternating}, by neurons under 0.5.
Output: o12_homes.txt"""
import sys
from pathlib import Path

import numpy as np

from nets import HERE, load

sys.dont_write_bytecode = True
P = load(); T = 8


def pairs(j, det, n=4000, seed=95):
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; rng = np.random.default_rng(seed); X = rng.standard_normal((400_000, T)); Y = np.take_along_axis(X, np.argsort(rng.random(X.shape), 1), 1)

    def st(X):
        h = np.zeros((len(X), 16))
        for t in range(T):
            h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
        q = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]
        return h, M, S, q[:, 0], q[:, 1]
    hA, M, S, mA, sA = st(X); hB, _, _, mB, sB = st(Y); far = np.maximum.reduce([mA, sA, mB, sB]) <= T - 3; diff = (mA != mB) & (sA != sB) & (mA != sB) & (sA != mB)
    k = np.flatnonzero((S > .2 * M) & far & diff & (hA[:, det].sum(1) < 1e-6 * M) & (hB[:, det].sum(1) < 1e-6 * M))[:n]
    return w, W, U, hA[k] / M[k, None], hB[k] / M[k, None], mA[k], sA[k], mB[k], sB[k]


def test(j, det, parts, names, title):
    """parts: list of 16 x 16 projections summing (on the non-detector neurons) to the identity"""
    w, W, U, hA, hB, mA, sA, mB, sB = pairs(j, det); n = len(hA); half = np.arange(n) % 2 == 0; row = lambda p, extra: 9 - (T - 1 - p) - extra; K = len(parts)
    D = np.stack([(hB - hA) @ Q.T for Q in parts]); now0, nowD = hA @ U.T, D @ U.T; th0, thD = hA @ W.T + 1.5 * w, D @ W.T
    sub = (np.arange(2 ** K)[:, None] >> np.arange(K)) & 1; both, now, then = np.zeros((2 ** K, n), bool), np.zeros((2 ** K, n), bool), np.zeros((2 ** K, n), bool)
    # subset sums by recursion on the lowest bit
    for a in range(0, 2 ** K, 64):
        s = sub[a:a + 64].astype(float); N0 = now0 + np.tensordot(s, nowD, 1); T0 = np.maximum(th0 + np.tensordot(s, thD, 1), 0) @ U.T
        now[a:a + 64] = N0[..., 2:].argmax(-1) + 2 == row(sB, 0); then[a:a + 64] = T0[..., 1:].argmax(-1) + 1 == row(mA, 1)
    both = now & then; sc = both[:, half].mean(1); best = np.argsort(-sc)[:4]; own = lambda h, s, m: ((h @ U.T)[:, 2:].argmax(1) + 2 == row(s, 0)) & ((np.maximum(h @ W.T + 1.5 * w, 0) @ U.T)[:, 1:].argmax(1) + 1 == row(m, 1))
    out.append(f"\n{title}: {n} pairs; ceiling (network right on both questions) A {own(hA, sA, mA).mean():.3f}, B {own(hB, sB, mB).mean():.3f}")
    for b in best:
        out.append(f"   {both[b, ~half].mean():.3f}  (now B's runner-up {now[b, ~half].mean():.3f}, then A's maximum {then[b, ~half].mean():.3f})   G = " + ", ".join(names[i] for i in range(K) if sub[b, i]))
    q = np.quantile(sc, [.5, .9, .99]); out.append(f"   all {2 ** K} subsets: median {q[0]:.3f}, 90% {q[1]:.3f}, 99% {q[2]:.3f}"); return sc, sub


E = np.eye(16); out = []
for j, det in ((574, [0, 3, 15]), (0, [4, 5, 9])):
    o = [n for n in range(16) if n not in det]; test(j, det, [np.outer(E[n], E[n]) for n in o], [str(n) for n in o], f"net {j} ({P['acc'][j]:.3f}), by neurons")
W, o = P["W"][0], [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); used, parts, names = set(), [], []
for i in np.argsort(-abs(lam)):
    if i not in used:
        g = [i] if abs(lam[i].imag) < 1e-9 else [i, int(np.argmin(abs(lam - lam[i].conj())))]; used |= set(g); Q = np.zeros((16, 16)); Q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; parts.append(Q); names.append(f"{abs(lam[i]):.2f}@{abs(np.degrees(np.angle(lam[i]))):.0f}")
test(0, [4, 5, 9], parts, names, "net 0 (ours), by modes (rate@angle)")
txt = "\n".join(out); print(txt); (HERE / "o12_homes.txt").write_text(txt + "\n", encoding="utf-8")
