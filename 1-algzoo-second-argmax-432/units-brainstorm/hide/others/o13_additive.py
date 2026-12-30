"""Runner, 2026-12-30 (angle 'Other networks'). Step 13: are the maximum and the runner-up stored as two patterns that ADD?   No coordinates needed.

From a history A make A_M (the maximum moved to another place: exchanged with a lower input), A_S (the runner-up moved) and A_MS (both).  If the two are separate patterns,
    state(A_MS) = state(A_M) + state(A_S) - state(A).
Put the right-hand side C into the network (negative activities left as they are: the next step reads the state linearly) and ask
    now: which input is on top (should be the runner-up's new place);   then: after a new maximum 1.5 M, which is on top (the maximum's new place).
Controls: A itself with the same questions (should fail), and A_MS (ceiling).  Also by size of S/M, and the length of C - A_MS against A - A_MS.
Guess: ours 0.75 on both questions, good at small S/M and bad near S = M (in slices: 'one mark' and 'two marks' are different patterns); net 574 0.85.
Output: o13_additive.txt"""
import numpy as np

from nets import HERE, load

P = load(); T = 8; out = []
D = np.load(HERE / "o6_holders.npz"); keep, acc = D["keep"], D["acc"]; best = [int(j) for j in keep[np.argsort(-acc)] if j > 1][:12]


def run(w, W, X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def test(j, n=150_000, seed=97):
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; rng = np.random.default_rng(seed); X = rng.standard_normal((n, T)); q = np.argsort(-X, 1); R = np.arange(n); m, s = q[:, 0], q[:, 1]
    z = rng.random((n, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; o = np.argsort(-z, 1); m2, s2 = o[:, 0], o[:, 1]              # two other places, not the last two

    def swap(X, *ab):
        Y = X.copy()
        for a, b in ab:
            Y[R, a], Y[R, b] = X[R, b], X[R, a]
        return Y
    k = (X[R, s] > .2 * X[R, m]) & (np.maximum(m, s) <= T - 3); S4 = [run(w, W, Y)[k] for Y in (X, swap(X, (m, m2)), swap(X, (s, s2)), swap(X, (m, m2), (s, s2)))]; M, S = X[R, m][k], X[R, s][k]; r = S / M
    det = (w ** 2 / (w ** 2 + (S4[0] @ W.T).var(0)) > .05) & (w > 0); q0 = np.all([h[:, det].sum(1) < 1e-6 * M for h in S4], 0); A, AM, AS, AMS = [h[q0] for h in S4]; M, r, m2, s2, m, s = M[q0], r[q0], m2[k][q0], s2[k][q0], m[k][q0], s[k][q0]
    row = lambda p, e: 9 - (T - 1 - p) - e
    now = lambda h, p: (h @ U.T)[:, 2:].argmax(1) + 2 == row(p, 0)
    then = lambda h, p: (np.maximum(h @ W.T + 1.5 * M[:, None] * w, 0) @ U.T)[:, 1:].argmax(1) + 1 == row(p, 1)
    C = AM + AS - A; b = [(r >= a) & (r < c) for a, c in ((.2, .4), (.4, .7), (.7, 1.01))]; L = lambda v: np.sqrt(((v / M[:, None]) ** 2).sum(1).mean())
    return len(M), [f(h, p).mean() for h in (C, AMS, A) for f, p in ((now, s2), (then, m2))], [(now(C, s2)[i].mean(), then(C, m2)[i].mean()) for i in b], L(C - AMS) / L(A - AMS), np.mean(now(C, s2) & then(C, m2))


out.append("            pairs   sum of patterns C: now  then  both  |  real A_MS: now  then | A: now then |  C by S/M .2-.4, .4-.7, .7-1: (now, then) | length of C - A_MS over A - A_MS")
for j in [0] + best:
    n, a, b, l, both = test(j); out.append(f"net {j:4d} ({P['acc'][j]:.3f}) {n:6,d}         {a[0]:.3f} {a[1]:.3f} {both:.3f}  |  {a[2]:.3f} {a[3]:.3f}  | {a[4]:.3f} {a[5]:.3f} | " + "  ".join(f"({x:.2f}, {y:.2f})" for x, y in b) + f" | {l:.2f}")
txt = "\n".join(out); print(txt); (HERE / "o13_additive.txt").write_text(txt + "\n", encoding="utf-8")
