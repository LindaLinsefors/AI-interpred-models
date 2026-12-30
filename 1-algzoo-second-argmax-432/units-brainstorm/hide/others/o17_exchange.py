"""Runner, 2026-12-30 (angles). Step 17: does the network store the two top places WITHOUT order, plus a hidden pointer to the maximum?

Exchange the maximum and the runner-up in the input (x -> x').  The equation h = S h(1 at both) + (M - S) h(1 at the maximum) says that everything cancels except
    h(x) - h(x') = (M - S) [ h(1 at p_M) - h(1 at p_S) ]                (nothing fitted; other inputs drop out)
State after 9 inputs and one 0.  Left = sum of squared error / sum of squares of the difference (uncentred: 1 = predicting no change).
Also: how large the change is against a control (the runner-up exchanged with a lower old input); which part of the change of the SCORES of old places is predicted;
and by mode for ours (share of the squared change that lies in each mode's part, and what the prediction leaves there).
Split: both at least 2 steps old / 3 steps; S/M below / above 0.7.
Guess: left 0.10 for ours, 0.10-0.2 for the others; clock share of the change 0.7.
Output: o17_exchange.txt"""
import numpy as np

from nets import HERE, load

P = load(); T, N = 9, 80_000; rng = np.random.default_rng(107); X = np.c_[rng.standard_normal((N, T)), np.zeros(N)]; R = np.arange(N); q = np.argsort(-X[:, :T], 1); m, s = q[:, 0], q[:, 1]
z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 1] = -1; low = z.argmax(1); M, S = X[R, m], X[R, s]; k = (S > .2 * M) & (np.maximum(m, s) <= T - 2)


def swap(X, a, b):
    Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y


def one(p):
    B = np.zeros_like(X); B[R, p] = 1; return B


IN = {"x": X, "ex": swap(X, m, s), "ctl": swap(X, s, low), "m": one(m), "s": one(s)}; D = np.load(HERE / "o6_holders.npz"); best = [int(j) for j in D["keep"][np.argsort(-D["acc"])] if j > 1][:10]; mid = [int(j) for j in D["keep"][(D["acc"] >= .90) & (D["acc"] < .93)][:20]]


def states(j):
    w, W = P["w"][j], P["W"][j]; H = {}
    for nm, B in IN.items():
        h = np.zeros((N, 16))
        for t in range(T + 1):
            h = np.maximum(B[:, t, None] * w + h @ W.T, 0)
        H[nm] = h[k]
    return {n: v / M[k, None] if n in ("x", "ex", "ctl") else v for n, v in H.items()}


g = ((M - S) / M)[k, None]; r = (S / M)[k]; age = (T - np.maximum(m, s))[k]


def net(j):
    H = states(j); d, p, c = H["x"] - H["ex"], g * (H["m"] - H["s"]), H["x"] - H["ctl"]; Uo = P["U"][j][:8] - P["U"][j][:8].mean(0); f = lambda a, b, i=slice(None): ((a - b)[i] ** 2).sum() / (a[i] ** 2).sum()
    gen = [f(d, p), f(d @ Uo.T, p @ Uo.T), np.sqrt((d ** 2).sum() / (c ** 2).sum()), f(d, p, age >= 3), f(d, p, r < .7), f(d, p, r >= .7), f(d, p[np.random.default_rng(1).permutation(len(p))])]
    return gen, d, p


out = [f"{k.sum():,} states (S > 0.2 M, both at least 2 steps old)", f"{'':26s} left: state | scores | change against control | both >= 3 steps old | S/M < 0.7 | S/M > 0.7 | prediction of another state"]
row = lambda nm, v: f"{nm:26s}       {v[0]:.3f} |  {v[1]:.3f} |        {v[2]:.2f}           |        {v[3]:.3f}        |   {v[4]:.3f}   |   {v[5]:.3f}   |   {v[6]:.2f}"; v0, d, p = net(0); out.append(row("ours (0.953)", v0))
out += [row(f"net {j} ({P['acc'][j]:.3f})", net(j)[0]) for j in best]; out.append(row("20 nets 0.90-0.93, median", np.median([net(j)[0] for j in mid], 0)))
W, o = P["W"][0], [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); used = set(); sc = P["U"][0][:8][:, o] - P["U"][0][:8][:, o].mean(0); out += ["", "ours by mode: rms change of the scores of old places (points per M) in each mode's part | left by the prediction"]
for i in np.argsort(-abs(lam)):
    if i not in used:
        e = [i] if abs(lam[i].imag) < 1e-9 else [i, int(np.argmin(abs(lam - lam[i].conj())))]; used |= set(e); Q = (V[:, e] @ L[e]).real; a, b = d[:, o] @ Q.T @ sc.T, p[:, o] @ Q.T @ sc.T; out.append(f"    {abs(lam[i]):.2f}@{abs(np.degrees(np.angle(lam[i]))):3.0f}   {np.sqrt((a ** 2).mean()):6.2f} | {((a - b) ** 2).sum() / (a ** 2).sum():.3f}      state part {np.sqrt(((d[:, o] @ Q.T) ** 2).sum(1).mean()):6.3f}")
a = d @ (P["U"][0][:8] - P["U"][0][:8].mean(0)).T; out.append(f"    all        {np.sqrt((a ** 2).mean()):6.2f}")
txt = "\n".join(out); print(txt); (HERE / "o17_exchange.txt").write_text(txt + "\n", encoding="utf-8")
