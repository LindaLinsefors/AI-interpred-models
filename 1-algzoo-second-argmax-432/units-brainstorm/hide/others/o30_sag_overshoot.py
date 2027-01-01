"""Runner, 2026-12-31.  Alder's rule for the trained network: the top (threshold of the new-maximum detector) sags below M by 0.8 times as much as the highest comparator threshold stands above M, age by age (correlation 0.95); the sag covers a release that would come late.
Alder's own caveat: both follow the same clock in our network.  Test in the other networks (other clocks): after a single 1 and a zeros (maximum a steps old when the next input comes, a = 1..8), in leads,
   overshoot(a) = highest comparator threshold - 1,   sag(a) = 1 - threshold of the detector of new maxima (positive input weight, off in calm states for a next input up to S, on for 1.3 M; the one whose mean threshold is closest to 1).
Controls: the overshoot of the same network at other ages (circular shifts), and of another network at the same ages.
Guess: median correlation over ages at least 0.5 in the others, controls near 0; slope 0.5 to 1.   Output: o30_sag_overshoot.txt"""
import numpy as np

import spread_lib as L
from nets import HERE, load

P = load(); nets = [0] + [j for j in range(2, len(P["acc"])) if P["acc"][j] >= .93]; X, k = L._Y, L._k; S = np.sort(X, 1)[:, -2]; rows = {}
for j in nets:
    w, W, U = P["w"][j], P["W"][j], P["U"][j]; step = lambda h, x: np.maximum(x * w + h @ W.T, 0); h = L.run(w, W, X); on = lambda x: step(h, x)[k] > 1e-6; a0, aS, a1 = on(0.), on(S[:, None]), on(1.3)
    C = np.flatnonzero((a0.mean(0) > .15) & ((a0 & ~a1).sum(0) > .7 * np.maximum(a0.sum(0), 1)) & (w < 0)); D = np.flatnonzero((w > 0) & (a0.mean(0) < .1) & (aS.mean(0) < .3) & (a1.mean(0) > .7)); s = step(np.zeros((1, 16)), 1.); p = []
    if len(C) < 2 or not len(D):
        continue
    for a in range(8):
        s = step(s, 0.) if a else s; p.append(-(s @ W.T)[0] / np.where(w == 0, np.nan, w))
    p = np.array(p); d = D[np.argmin(np.abs(p[:, D].mean(0) - 1))]; c = p[:, C]
    if np.abs(p[:, d].mean() - 1) > .5 or np.abs(c).max() > 3:
        continue
    rows[j] = (c.max(1) - 1, 1 - p[:, d])
J = list(rows); O, G = np.array([rows[j][0] for j in J]), np.array([rows[j][1] for j in J]); cor = lambda a, b: np.corrcoef(a, b)[0, 1]; oth = np.array(J) != 0; Oo, Go = O[oth], G[oth]; q = lambda v: f"{np.median(v):+.2f} [{np.quantile(v, .1):+.2f}, {np.quantile(v, .9):+.2f}]"; rng = np.random.default_rng(0)
fit = lambda a, b: np.polyfit(a, b, 1); c0 = np.array([cor(a, b) for a, b in zip(Oo, Go)]); shift = np.array([[cor(np.roll(a, s), b) for s in range(1, 8)] for a, b in zip(Oo, Go)]).mean(1); perm = rng.permutation(len(Oo)); cross = np.array([cor(Oo[perm[i]], Go[i]) for i in range(len(Oo)) if perm[i] != i])
f = lambda v: " ".join(f"{x:+.2f}" for x in v); out = [f"ours:  overshoot {f(O[0])}", f"       sag       {f(G[0])}   correlation {cor(O[0], G[0]):.2f}, slope through zero {np.sum(O[0] * G[0]) / np.sum(O[0] ** 2):.2f}", "", f"{len(Oo)} other networks at 0.93 or better with a clear detector and comparators",
       f"  mean over ages: overshoot {q(Oo.mean(1))}, sag {q(Go.mean(1))};  correlation of the two means over networks {cor(Oo.mean(1), Go.mean(1)):+.2f}", f"  correlation over the 8 ages within a network {q(c0)};  above 0.5 in {np.mean(c0 > .5):.2f}, below 0 in {np.mean(c0 < 0):.2f}", f"  controls: overshoot shifted in age {q(shift)};  overshoot of another network {q(cross)}",
       f"  all ages and networks together: correlation {cor(Oo.ravel(), Go.ravel()):+.2f}, sag = {fit(Oo.ravel(), Go.ravel())[0]:.2f} overshoot {fit(Oo.ravel(), Go.ravel())[1]:+.2f}"]
b = P["acc"][np.array(J)[oth]] >= .95; out.append(f"  the {b.sum()} at 0.95 or better: correlation within a network {q(c0[b])}")
txt = "\n".join(out); print(txt); (HERE / "o30_sag_overshoot.txt").write_text(txt + "\n", encoding="utf-8")
