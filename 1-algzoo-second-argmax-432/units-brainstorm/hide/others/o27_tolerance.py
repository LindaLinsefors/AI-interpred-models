"""Runner, 2026-12-30. Alder's answer to "what does the wide spread of the thresholds buy?" (Builder/comparison.md, section 4): dip of the ceiling = spread x read weight; a narrow spread needs large read weights, and those amplify small errors of the weights.
A. Recomputed with my code: accuracy when every nonzero weight is off by a random relative error, for ours, Alder's hand-built network and the 28 best other trained ones.
B. The explanation needs trained networks to have wide spreads and small read weights in general.  Comparators by function (o23).  Thresholds p_n(a) after a single 1 and a zeros, in leads above the runner-up;
   half range = half the distance between the highest and the lowest comparator, mean over a = 1..8;  read weight G_n(a) = (U[9-a, n] - U[9, n]) |w_n| / (score points per input unit): how strongly the ceiling at age a follows threshold n (adds up to about 1 over n).
Guess: A within 2 points of Alder's numbers, the others like ours;  B in all networks half range at least 0.2 and largest |G| at most 5.   Output: o27_tolerance.txt"""
import json

import numpy as np

from nets import HERE, load

P = load(); Z = np.load("C:/Users/linda/VS Code Workspace/Builder/my_weights.npz"); alder = tuple(np.asarray(Z[k], float) for k in ("w", "W", "U")); net = lambda j: alder if j == "alder" else (P["w"][j], P["W"][j], P["U"][j]); best = [i for i in np.argsort(-P["acc"]) if P["acc"][i] >= .95 and i > 1][:28]; rng = np.random.default_rng(27); X = rng.standard_normal((60_000, 10)); y = np.argsort(-X, 1)[:, 1]
def acc(q, eps, seed, n):
    r = np.random.default_rng(seed); w, W, U = (v * (1 + eps * r.standard_normal(v.shape)) for v in q); h = np.zeros((n, 16))
    for t in range(10):
        h = np.maximum(X[:n, t:t + 1] * w + h @ W.T, 0)
    return np.mean((h @ U.T).argmax(1) == y[:n])
eps = (0, .001, .003, .01, .03); out = ["A. accuracy with a random relative error in every weight", f"{'error':>6s} {'ours':>7s} {'Alder':>7s}   28 best others: median [lowest, highest]"]
for e in eps:
    m = lambda j, k, n: np.mean([acc(net(j), e, 100 + s, n) for s in range(k if e else 1)]); o = [m(j, 2, 15_000) for j in best]; out.append(f"{e:6.3f} {m(0, 8, 60_000):7.3f} {m('alder', 8, 60_000):7.3f}   {np.median(o):.3f} [{min(o):.3f}, {max(o):.3f}]")
nets = [0, "alder"] + sorted({r["net"] for r in json.loads((HERE / "o19_cuts.json").read_text(encoding="utf-8")) if r["net"]}); n = 8; Y = rng.standard_normal((20_000, n)); Y = Y[Y.max(1) > .3]; Y /= Y.max(1, keepdims=True); N = len(Y); od = np.argsort(-Y, 1); k0 = (Y[np.arange(N), od[:, 1]] > .2) & (od[:, :2].max(1) <= n - 3); rows = {}
for j in nets:
    w, W, U = net(j); step = lambda h, x: np.maximum(x * w + h @ W.T, 0); h = np.zeros((N, 16))
    for t in range(n):
        h = step(h, Y[:, t, None])
    a0, a1 = step(h, 0.)[k0] > 1e-6, step(h, 1.3)[k0] > 1e-6; C = np.flatnonzero((a0.mean(0) > .15) & ((a0 & ~a1).sum(0) > .7 * np.maximum(a0.sum(0), 1)) & (w < 0)); g = step(h, 0.); dx = .02; g2 = step(h, dx); unit = np.median((((g2 - g) @ U[9]) - ((g2 - g) @ U[1:8].T).mean(1))[k0]) / dx
    s = step(np.zeros((1, 16)), 1.); p = []
    for a in range(1, 9):
        s = step(s, 0.) if a > 1 else s; p.append((-(s @ W.T)[0] / np.where(w == 0, np.nan, w))[C])
    p = np.array(p); G = (U[1:9] - U[9])[:, C] * np.abs(w[C]) / unit; rows[j] = (len(C), np.mean(p.max(1) - p.min(1)) / 2 if len(C) > 1 else np.nan, np.abs(G).max(), np.median(np.abs(G)), np.median(G.sum(1)))
A = np.array([rows[j] for j in nets[2:]]); q = lambda v: f"{np.nanmedian(v):.2f} [{np.nanquantile(v, .1):.2f}, {np.nanquantile(v, .9):.2f}], extremes {np.nanmin(v):.2f}, {np.nanmax(v):.2f}"; out += ["", f"B. {'':34s} {'ours':>6s} {'Alder':>7s}   68 other trained networks: median [10%, 90%], extremes"]
for i, nm in enumerate(("comparators", "half range of the thresholds (leads)", "largest read weight |G|", "median |G|", "sum of G over the comparators")):
    out.append(f"   {nm:36s} {rows[0][i]:6.2f} {rows['alder'][i]:7.2f}   {q(A[:, i])}")
clean = np.array([abs(rows[j][4] - 1) < .1 and rows[j][1] < 1.5 for j in nets[2:]]); drop = np.array([acc(net(j), 0, 0, 20_000) - np.mean([acc(net(j), .01, 300 + s, 20_000) for s in range(3)]) for j in nets[2:]]); rank = lambda v: np.argsort(np.argsort(v)); rho = lambda u, v: np.corrcoef(rank(u), rank(v))[0, 1]; c = clean
out += ["", f"C. do larger read weights make a trained network less tolerant?  {c.sum()} of the 68 with a clean set of comparators (G adds up to 0.9 to 1.1, half range below 1.5)", f"   half range {q(A[c, 1])};  largest |G| {q(A[c, 2])}",
        f"   loss of accuracy at 1% error {q(drop[c])};  rank correlation of the loss with the largest |G| {rho(drop[c], A[c, 2]):+.2f}, with the half range {rho(drop[c], A[c, 1]):+.2f};  of the largest |G| with the half range {rho(A[c, 2], A[c, 1]):+.2f}"]
out += ["   the networks with the largest |G| (net, accuracy, comparators, half range, |G|, loss): " + ";  ".join(f"{j} {P['acc'][j]:.3f} {rows[j][0]} {rows[j][1]:.2f} {rows[j][2]:.1f} {drop[i]:.2f}" for i, j in sorted(enumerate(nets[2:]), key=lambda t: -rows[t[1]][2])[:6])]
txt = "\n".join(out); print(txt); (HERE / "o27_tolerance.txt").write_text(txt + "\n", encoding="utf-8")
