"""Runner, 2026-12-30 (angles). Does the ceiling / deficit view (Juniper's cut; ../page_two_parts.py) hold in the other networks?
Comparators by function, as in o1/o2: on in more than 15% of these states, and switched off by a next input of 1.3 M in more than 70% of the cases in which they were on (two definitions by the size of w_n came first; they missed all of them in some networks and took one too many in ours).  States after 8 inputs, top two at least 2 steps old, S > 0.2 M, M = 1, read after one more input 0; places against the newest
place, divided by the network's own points per unit of input.   ceiling_i = comparators' part, deficit_i = -(the rest).
Printed per network: ceiling at the maximum minus S, at the runner-up minus M, at the others minus M;  deficit at the maximum;  is the place with the smallest deficit the maximum;  is it the place named after 1.5 M;
spread of (r - min(x, S)) at the runner-up.     Guess: ceiling at the maximum within 0.25 of S and at the runner-up within 0.25 of M in most networks at 0.95 or better.
Output: o23_ceiling.txt"""
import json

import numpy as np

from nets import HERE, load

P = load(); nets = [0] + sorted({r["net"] for r in json.loads((HERE / "o19_cuts.json").read_text(encoding="utf-8")) if r["net"]}); n = 8; X = np.random.default_rng(2311).standard_normal((40_000, n)); X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; k0 = (S > .2) & (np.maximum(m, s) <= n - 3); rows = []
for j in nets:
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; h = np.zeros((N, 16)); step = lambda h, x: np.maximum(x * w + h @ W.T, 0)
    for t in range(n):
        h = step(h, X[:, t, None])
    a0, a1 = step(h, 0.)[k0] > 1e-6, step(h, 1.3)[k0] > 1e-6; C = np.flatnonzero((a0.mean(0) > .15) & ((a0 & ~a1).sum(0) > .7 * np.maximum(a0.sum(0), 1))); O = np.setdiff1d(np.arange(16), C); g = step(h, 0.); dx = .05; unit = np.median(((step(h, dx) @ U[9]) - (g @ U[9]) - ((step(h, dx) - g) @ U[1:9].T).mean(1))[k0]) / dx
    D = (U[1:1 + n] - U[9]) / unit; c, d = g[:, C] @ D[:, C].T, -(g[:, O] @ D[:, O].T); r = c - d; old = np.ones((N, n), bool); old[R, m] = old[R, s] = False; old[:, -1] = False; old &= k0[:, None]; k = k0; dd = d[:, :-1]; named = (step(h, 1.5) @ U.T)[:, 1:1 + n - 1].argmax(1)
    rows.append((j, P["acc"][j], len(C), np.mean((c[R, m] - S)[k]), np.mean((c[R, s] - 1)[k]), np.mean((c - 1)[old]), np.mean(d[R, m][k]), np.mean((dd.argmin(1) == m)[k]), np.mean((dd.argmin(1) == named)[k]), np.std((r[R, s] - S)[k]), np.mean((r[R, m] - S)[k]), np.std((c[R, s] - 1)[k])))
A = np.array(rows); q = lambda v: f"{np.median(v):+.2f} [{np.quantile(v, .1):+.2f}, {np.quantile(v, .9):+.2f}]"; H = ["comparators", "ceiling at max - S", "ceiling at runner-up - M", "at others - M", "deficit at max", "smallest deficit = max", "smallest deficit = named then", "sd of r_ru - S", "r_max - S", "sd of ceiling at ru"]; out = [" " * 32 + "ours      all others              others >= 0.95          0.90 to 0.95"]
for i, nm in enumerate(H):
    a = A[1:]; out.append(f"{nm:30s} {A[0, i + 2]:+.2f}    {q(a[:, i + 2])}   {q(a[a[:, 1] >= .95, i + 2])}   {q(a[a[:, 1] < .95, i + 2])}")
a = A[1:]; out.append(f"ceiling at the maximum within 0.25 of S and at the runner-up within 0.25 of M: {np.mean((abs(a[:, 3]) < .25) & (abs(a[:, 4]) < .25)):.2f} of the others ({np.mean(((abs(a[:, 3]) < .25) & (abs(a[:, 4]) < .25))[a[:, 1] >= .95]):.2f} of those >= 0.95)")
txt = "\n".join(out); print(txt); (HERE / "o23_ceiling.txt").write_text(txt + "\n", encoding="utf-8")
