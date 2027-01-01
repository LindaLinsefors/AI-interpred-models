"""Runner, 2026-12-31.  Alder's prediction (mail 01:32): across trained networks the tolerance to random errors in the weights (accuracy with every weight off by 0.3%, here also 1%, divided by the accuracy with exact weights)
goes with how far a network holds the maximum below the runner-up when the two are nearly equal (margin at a tie, units of M), and not with the largest read weight.
My rival: it goes with the size of what must cancel in the scores: cancel = sqrt(sum over neurons of ((U[place of S] - U[newest]) h)^2) / points per input unit, in M (a random error eps in U moves the score by eps times this).
Networks at 0.93 or better.  Rank correlations, and each predictor with the other held fixed.   Guess of mine: cancel -0.5 or stronger, margin +0.2 to +0.4.   Output: o33_what_carries_tolerance.txt"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import spread_lib as L
from nets import HERE, load

P = load(); F = np.float32; J = [0] + [j for j in range(2, len(P["acc"])) if P["acc"][j] >= .93]; r = np.random.default_rng(3301); X = r.standard_normal((12_000, 10)).astype(F); y = np.argsort(-X, 1)[:, 1]
Y = r.standard_normal((60_000, 8)); Y = Y[Y.max(1) > .3]; Y /= Y.max(1, keepdims=True); od = np.argsort(-Y, 1); S = Y[np.arange(len(Y)), od[:, 1]]; k = (od[:, :2].max(1) <= 5) & (S > .9); Yt, ot = Y[k], od[k]; k2 = (od[:, :2].max(1) <= 5) & (S > .2); Yc, oc = Y[k2][:4000], od[k2][:4000]
def one(j):
    q = [P[a][j] for a in ("w", "W", "U")]; w, W, U = q; acc = []
    for eps, n in ((0, 1), (.003, 10), (.01, 10)):
        v = []
        for s in range(n):
            g = np.random.default_rng([j, s, 77]); a, b, c = ((x * (1 + eps * g.standard_normal(x.shape))).astype(F) for x in q); h = np.zeros((len(X), 16), F)
            for t in range(10):
                h = np.maximum(X[:, t:t + 1] * a + h @ b.T, 0)
            v.append(np.mean((h @ c.T).argmax(1) == y))
        acc.append(np.mean(v))
    step = lambda h, x: np.maximum(x * w + h @ W.T, 0); g, g2 = step(L.run(w, W, Yt), 0.), step(L.run(w, W, Yt), .02); unit = np.median(((g2 - g) @ U[9]) - ((g2 - g) @ U[1:8].T).mean(1)) / .02; s = g @ U.T; R = np.arange(len(Yt)); mar = np.median(s[R, ot[:, 1] + 1] - s[R, ot[:, 0] + 1]) / unit
    c = step(L.run(w, W, Yc), 0.); can = np.median(np.sqrt((((U[oc[:, 1] + 1] - U[9]) * c) ** 2).sum(1))) / unit; m = L.measure(w, W, U); return acc[1] / acc[0], acc[2] / acc[0], mar, can, m["G"] if m["n"] > 1 and abs(m["sumG"] - 1) < .1 else np.nan, acc[0]
with ThreadPoolExecutor(6) as ex:
    A = np.array(list(ex.map(one, J)))
rank = lambda v: np.argsort(np.argsort(v)).astype(float); nm = ("margin at a tie", "cancel", "largest read weight", "accuracy itself"); f = lambda v: f"{np.nanmedian(v):.3f} [{np.nanquantile(v, .1):.3f}, {np.nanquantile(v, .9):.3f}]"; o = A[1:]; out = [f"{len(o)} networks at 0.93 or better;  tolerance at 0.3% {f(o[:, 0])}, at 1% {f(o[:, 1])}   (ours {A[0, 0]:.3f}, {A[0, 1]:.3f})", ""]
def part(a, b, c):
    a, b, c = rank(a), rank(b), rank(c); res = lambda u: u - np.polyval(np.polyfit(c, u, 1), c); return np.corrcoef(res(a), res(b))[0, 1]
for i, n in enumerate(nm):
    v = o[:, 2 + i]; k = np.isfinite(v); out.append(f"{n:22s} {f(v)} (ours {A[0, 2 + i]:.3f});  rank correlation with the tolerance at 0.3% {np.corrcoef(rank(v[k]), rank(o[k, 0]))[0, 1]:+.2f}, at 1% {np.corrcoef(rank(v[k]), rank(o[k, 1]))[0, 1]:+.2f}   (n {k.sum()})")
out += ["", f"margin with cancel held fixed {part(o[:, 2], o[:, 0], o[:, 3]):+.2f}, {part(o[:, 2], o[:, 1], o[:, 3]):+.2f};  cancel with the margin held fixed {part(o[:, 3], o[:, 0], o[:, 2]):+.2f}, {part(o[:, 3], o[:, 1], o[:, 2]):+.2f}   (0.3%, 1%);  chance level for |correlation| at this n: {2 / np.sqrt(len(o)):.2f}"]
big = np.array([P["acc"][j] for j in J[1:]]); rr = lambda u, v: np.corrcoef(rank(u), rank(v))[0, 1]; hi = big >= .945; out += ["", f"is the margin paid for in accuracy? (Alder, 01:50)  rank correlation of the margin at a tie with the accuracy (40,000 other sequences) {rr(o[:, 2], big):+.2f};  among the {hi.sum()} networks at 0.945 or better {rr(o[hi, 2], big[hi]):+.2f}",
        "   accuracy by margin, five equal groups from small to large: " + ",  ".join(f"{np.median(o[g, 2]):.2f} M: {np.median(big[g]):.4f}" for g in np.array_split(np.argsort(o[:, 2]), 5))]
txt = "\n".join(out); print(txt); (HERE / "o33_what_carries_tolerance.txt").write_text(txt + "\n", encoding="utf-8")
