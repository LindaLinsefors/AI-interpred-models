"""Runner, 2026-12-30 (angle 'Other networks'). Step 8: how explicitly do the networks hold the two values M and S?

(A) net 574 (best, 0.963): neurons 13, 15, 4, 0 against M, (x - M)+, S, (x - S)+ on random sequences: after rescaling each by one number, rms error / M, all states with
    S > 0.2 M after 3..10 inputs, right after an event and later.
    The pulse of a detector is taken up one step later, so 13 + pulse of 15 (and 4 + pulses of 0, 15) is the value 'including what is on its way'.
(B) all networks with a running answer (accuracy >= 0.85): error of the best single neuron for M and for S (one factor), and of the best fixed linear reading of all
    16 neurons (fitted on one half of the sequences, scored on the other), rms / M, states after 7 inputs; rank correlation with accuracy.
Guesses: (A) below 0.03 M for all four once settled.  (B) S-reading error correlates with accuracy at about -0.5, more than the M-reading; ours: S 0.10, M 0.04.
Output: o8_values.txt / .npz"""
import numpy as np

from nets import HERE, load

P = load(); rng = np.random.default_rng(9); out = []


def states(w, W, X):
    h = np.zeros((len(X), 16)); H = []
    for s in range(X.shape[1]):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0); H.append(h)
    return np.stack(H, 1)


X = rng.standard_normal((30_000, 10)); j = 574; w, W = P["w"][j], P["W"][j]; H = states(w, W, X); srt = -np.sort(-np.where(np.arange(10)[None, None] <= np.arange(10)[None, :, None], X[:, None], -9), 2); M, S = srt[..., 0], srt[..., 1]
k = (S > .2 * M) & (np.arange(10) >= 2); prevM, prevS = np.roll(M, 1, 1), np.roll(S, 1, 1); ev = X > prevS; k0 = k & (np.arange(10) >= 3) & (prevS > 0)
scale = lambda y, v: (y / M @ (v / M) if y.ndim == 1 else 0) / ((y / M) ** 2).sum()
q3 = lambda e: f"median {np.median(e):+.3f} [{np.quantile(e, .1):+.3f}, {np.quantile(e, .9):+.3f}], rms {np.sqrt(np.mean(e ** 2)):.3f}"
fl = {"13": H[..., 13], "15": H[..., 15], "4": H[..., 4], "0": H[..., 0]}
nxt = np.maximum(H @ W.T, 0)                                             # state one quiet step on (next input 0): pulses delivered
out.append("(A) net 574, errors / M (one factor per neuron); 'delivered' = one quiet step later")
for nm, y, v, kk in (("13 delivered = M", nxt[..., 13], M, k), ("4 delivered = S", nxt[..., 4], S, k), ("15 = (x - M)+", H[..., 15], np.maximum(X - prevM, 0), k0), ("0 = (x - S)+", H[..., 0], np.maximum(X - prevS, 0), k0)):
    a, b, m = y[kk], v[kk], M[kk]; c = (a / m @ (b / m)) / ((a / m) ** 2).sum(); e = (c * a - b) / m; out.append(f"    {nm:20s} {q3(e)}   R2 of value / M: {1 - np.var(e) / np.var(b / m):.4f}" + (f";  4: right after an event rms {np.sqrt(np.mean(e[ev[kk]] ** 2)):.3f}, else {np.sqrt(np.mean(e[~ev[kk]] ** 2)):.3f}" if nm[0] == "4" else ""))
sc = lambda y, v, kk: ((y[kk] / M[kk]) @ (v[kk] / M[kk])) / ((y[kk] / M[kk]) ** 2).sum(); c13, c4, c15, c0 = sc(nxt[..., 13], M, k), sc(nxt[..., 4], S, k), sc(H[..., 15], np.maximum(X - prevM, 0), k0), sc(H[..., 0], np.maximum(X - prevS, 0), k0)
out.append(f"    weights in these units:  M' = {W[13, 13]:.3f} M {W[13, 15] * c13 / c15:+.3f} (x - M)+ {W[13, 0] * c13 / c0:+.3f} (x - S)+ {W[13, 4] * c13 / c4:+.3f} S;   S' = {W[4, 4]:.3f} S {W[4, 0] * c4 / c0:+.3f} (x - S)+ {W[4, 15] * c4 / c15:+.3f} (x - M)+ {W[4, 13] * c4 / c13:+.3f} M")

D = np.load(HERE / "o6_holders.npz"); keep, acc = D["keep"], D["acc"]; X = rng.standard_normal((6000, 7)); q = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = S > .2 * M; X, M, S = X[k], M[k], S[k]; half = np.arange(len(X)) % 2 == 0
E = []
for j in keep:
    h = states(P["w"][j], P["W"][j], X)[:, -1]; h = np.maximum(h @ P["W"][j].T, 0) / M[:, None]; r = []          # delivered
    for v in (np.ones(len(M)), S / M):
        c = (h * v[:, None]).sum(0) / ((h ** 2).sum(0) + 1e-12); r.append(np.sqrt(((h * c - v[:, None]) ** 2).mean(0)).min()); co = np.linalg.lstsq(h[half], v[half], rcond=None)[0]; r.append(np.sqrt(np.mean((h[~half] @ co - v[~half]) ** 2)))
    E.append(r)
E = np.array(E); np.savez(HERE / "o8_values.npz", keep=keep, acc=acc, E=E); rk = lambda v: np.argsort(np.argsort(v)); g = keep > 1; names = ("M, best neuron", "M, best reading", "S, best neuron", "S, best reading")
out += ["", "(B) rms error / M, one quiet step after the 7th input; median [10%, 90%] over networks", "band          n   " + "   ".join(f"{n:^22s}" for n in names)]
for nm, b in [("ours", keep == 0)] + [(f"{lo:.2f}-{hi:.2f}", (acc >= lo) & (acc < hi) & g) for lo, hi in ((.85, .90), (.90, .93), (.93, .95), (.95, 1))]:
    out.append(f"{nm:10s} {b.sum():4d}   " + "   ".join(f"{np.median(E[b, i]):.3f} [{np.quantile(E[b, i], .1):.3f}, {np.quantile(E[b, i], .9):.3f}]" for i in range(4)))
out.append("rank correlation with accuracy: " + "  ".join(f"{n} {np.corrcoef(rk(E[g, i]), rk(acc[g]))[0, 1]:+.2f}" for i, n in enumerate(names)))
for lo in (.90, .95):
    b = g & (acc >= lo); out.append(f"accuracy >= {lo}: one neuron holds M within 0.03 M in {np.mean(E[b, 0] < .03):.2f} of the networks, S within 0.03 M in {np.mean(E[b, 2] < .03):.2f}, within 0.06 M in {np.mean(E[b, 2] < .06):.2f};  S readable within 0.05 M in {np.mean(E[b, 3] < .05):.2f}")
out.append("networks with one neuron for S within 0.05 M: " + ", ".join(f"{int(i)} ({a:.3f}; {e:.3f})" for i, a, e in sorted(zip(keep[g & (E[:, 2] < .05)], acc[g & (E[:, 2] < .05)], E[g & (E[:, 2] < .05), 2]), key=lambda z: -z[1])[:14]))
txt = "\n".join(out); print(txt); (HERE / "o8_values.txt").write_text(txt + "\n", encoding="utf-8")
