"""Runner, 2026-12-30 (angles). Step 14: move ONE of the two top inputs; which neurons (or modes) carry its place?   python -B o14_one_moves.py

B = A with the runner-up exchanged with a lower input (or: with the maximum exchanged with a lower input); everything else equal, both states quiet.
Swap a subset G from B into A.   Runner-up moved:  now = the network names its new place;  then (new maximum 1.5 M) = names the maximum (same place in A and B).
                                 Maximum moved:    now = names the runner-up (same place);  then = names the maximum's new place.
Best subset for each size, chosen on half of the pairs, scored on the other half.  Control: swapping the COMPLEMENT of the best subset (should leave the old place).
Guess: ours, runner-up: neurons 3, 13, 15 give 0.7;  the maximum needs 8 or more.
Output: o14_one_moves.txt"""
import numpy as np

from nets import HERE, load

P = load(); T, out = 8, []


def run(w, W, X):
    h = np.zeros((len(X), 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def pairs(j, det, move, n=3000, seed=99):
    w, W = P["w"][j], P["W"][j]; rng = np.random.default_rng(seed); X = rng.standard_normal((120_000, T)); R = np.arange(len(X)); q = np.argsort(-X, 1); m, s = q[:, 0], q[:, 1]
    z = rng.random(X.shape); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; new = z.argmax(1); old = s if move == "runner-up" else m; Y = X.copy(); Y[R, old], Y[R, new] = X[R, new], X[R, old]
    hA, hB = run(w, W, X), run(w, W, Y); M, S = X[R, m], X[R, s]; k = np.flatnonzero((S > .2 * M) & (np.maximum(m, s) <= T - 3) & (hA[:, det].sum(1) < 1e-6 * M) & (hB[:, det].sum(1) < 1e-6 * M))[:n]
    sN, mN = (new, m) if move == "runner-up" else (s, new); return hA[k] / M[k, None], hB[k] / M[k, None], sN[k], mN[k], s[k], m[k]


def test(j, det, parts, names, title, move):
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; hA, hB, sN, mN, sO, mO = pairs(j, det, move); n = len(hA); half = np.arange(n) % 2 == 0; row = lambda p, e: 9 - (T - 1 - p) - e; K = len(parts)
    D = np.stack([(hB - hA) @ Q.T for Q in parts]); now0, nowD, th0, thD = hA @ U.T, D @ U.T, hA @ W.T + 1.5 * w, D @ W.T; sub = (np.arange(2 ** K)[:, None] >> np.arange(K)) & 1; ok = np.zeros((2 ** K, n), bool); a1, a2 = ok.copy(), ok.copy(); old = ok.copy()
    for a in range(0, 2 ** K, 64):
        c = sub[a:a + 64].astype(float); x = (now0 + np.tensordot(c, nowD, 1))[..., 2:].argmax(-1) + 2; y = (np.maximum(th0 + np.tensordot(c, thD, 1), 0) @ U.T)[..., 1:].argmax(-1) + 1; a1[a:a + 64], a2[a:a + 64] = x == row(sN, 0), y == row(mN, 1)
        old[a:a + 64] = (x == row(sO, 0)) & (y == row(mO, 1))
    ok = a1 & a2; sc = ok[:, half].mean(1); size = sub.sum(1); full = 2 ** K - 1
    out.append(f"\n{title}, {move} moved, {n} pairs; all parts swapped {ok[full, ~half].mean():.3f}, none {ok[0, ~half].mean():.3f}")
    for z in range(1, K):
        i = np.flatnonzero(size == z); b = i[sc[i].argmax()]
        if z <= 9 or sc[b] > .9:
            out.append(f"   {z:2d} parts: both right {ok[b, ~half].mean():.3f}  (now {a1[b, ~half].mean():.3f}, then {a2[b, ~half].mean():.3f});  complement swapped instead: old places {old[full ^ b, ~half].mean():.3f}   G = " + ", ".join(names[k] for k in range(K) if sub[b, k]))


E = np.eye(16); W0, o = P["W"][0], [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W0[np.ix_(o, o)]); L = np.linalg.inv(V); used, modes, mn = set(), [], []
for i in np.argsort(-abs(lam)):
    if i not in used:
        g = [i] if abs(lam[i].imag) < 1e-9 else [i, int(np.argmin(abs(lam - lam[i].conj())))]; used |= set(g); Q = np.zeros((16, 16)); Q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; modes.append(Q); mn.append(f"{abs(lam[i]):.2f}@{abs(np.degrees(np.angle(lam[i]))):.0f}")
for move in ("runner-up", "maximum"):
    test(0, [4, 5, 9], [np.outer(E[n], E[n]) for n in o], [str(n) for n in o], "ours, neurons", move); test(0, [4, 5, 9], modes, mn, "ours, modes", move)
    o5 = [n for n in range(16) if n not in (0, 3, 15)]; test(574, [0, 3, 15], [np.outer(E[n], E[n]) for n in o5], [str(n) for n in o5], "net 574, neurons", move)
txt = "\n".join(out); print(txt); (HERE / "o14_one_moves.txt").write_text(txt + "\n", encoding="utf-8")
