"""Runner, 2026-12-30 (angle 'Other networks'). Step 11: net 574, what each group of neurons says about the maximum's and the runner-up's place.

Quiet states after 9 inputs (S > 0.2 M, both >= 2 steps old, no detector pulse).  Scores of old places, each group's share; relative to the mean over the OTHER old
places (not maximum, not runner-up), in units of 62 points (= one input unit), regressed on (M - S, S).
Then: zero one group in the state and read the answer; and zero it, then take one real step (does the network carry on?).
Guess: the group wiped at a new maximum (1, 5, 6, 10, 11) pulls the maximum down by about M - S, the rest shows it at M: as comparators and belt do in ours; zeroing it
makes the network name the maximum in > 90%.
Output: o11_groups574.txt"""
import numpy as np

from nets import HERE, load

P = load(); out = []


def states(j, N=200_000, T=9, seed=93):
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; X = np.random.default_rng(seed).standard_normal((N, T)); h = np.zeros((N, 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    q = np.argsort(-X, 1); R = np.arange(N); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; aM, aS = T - 1 - q[:, 0], T - 1 - q[:, 1]
    return w, W, U, h, M, S, aM, aS, X


for j, groups, det in ((574, {"13 (M)": [13], "4 (S)": [4], "wiped: 1 5 6 10 11": [1, 5, 6, 10, 11], "clock of M: 8 9": [8, 9], "places: 2 7 12 14": [2, 7, 12, 14]}, [0, 3, 15]),
                       (0, {"comparators 1 6 7 8": [1, 6, 7, 8], "neuron 2": [2], "belt: 0 3 10-15": [0, 3, 10, 11, 12, 13, 14, 15]}, [4, 5, 9])):
    w, W, U, h, M, S, aM, aS, X = states(j); k = (S > .2 * M) & (aM >= 2) & (aS >= 2) & (h[:, det].sum(1) < 1e-6 * M); h, M, S, aM, aS = h[k], M[k], S[k], aM[k], aS[k]; R = np.arange(len(M))
    Us = U[::-1]; ages = np.arange(2, 9); oth = (ages[None] != aM[:, None]) & (ages[None] != aS[:, None]); D = np.c_[M - S, S]
    out += ["", f"net {j} ({P['acc'][j]:.3f}), {len(M):,} quiet states; share of each group in score(place) - mean of the other old places, = a (M - S) + b S, units of 62 points", f"   {'group':22s}   maximum:  a     b   (rms left)     runner-up:  a     b   (rms left)"]

    def rel(g, a):
        s = h[:, g] @ Us[2:9][:, g].T; return (s[R, a - 2] - (s * oth).sum(1) / oth.sum(1)) / 62
    for nm, g in list(groups.items()) + [("all", list(range(16)))]:
        row = f"   {nm:22s} "
        for a in (aM, aS):
            y = rel(g, a); c = np.linalg.lstsq(D / M[:, None], y / M, rcond=None)[0]; row += f"   {c[0]:+6.2f} {c[1]:+6.2f}  ({np.sqrt(np.mean((y / M - D / M[:, None] @ c) ** 2)):.2f} M)    "
        out.append(row)
    n = len(M); ans = lambda H, sh=0: (H @ Us[:9 + sh].T)[:, 2 + sh:].argmax(1) + 2
    f = lambda a: f"runner-up {np.mean(a == aS):.3f}, maximum {np.mean(a == aM):.3f}, other {np.mean((a != aS) & (a != aM)):.3f}"
    out.append(f"   best old place, all neurons: {f(ans(h))}")
    for nm, g in groups.items():
        z = h.copy(); z[:, g] = 0; out.append(f"      {nm} set to 0:  {f(ans(z))}")
    # a real new maximum instead: next input 1.5 M; best old place one and two steps later
    H1 = np.maximum(1.5 * M[:, None] * w + h @ W.T, 0); H2 = np.maximum(H1 @ W.T, 0); out.append(f"   after a new maximum 1.5 M, at once: {f(ans(H1, 1))};  one step later: {f(ans(H2, 2) )}")
txt = "\n".join(out); print(txt); (HERE / "o11_groups574.txt").write_text(txt + "\n", encoding="utf-8")
