"""Runner, 2026-12-30. Why is the maximum held 0.13 M under the runner-up?   Idea: the ceiling is a smooth curve,  C_i = M - beta (M - S) cos(phi d_i),  d_i = distance to the maximum in steps.
It must dip below S at the maximum (beta > 1), or the maximum is named, and stay above S at the maximum's neighbours (beta cos(phi) < 1), or a runner-up next to the maximum is cut off:
1 < beta < 1 / cos(42.75 deg) = 1.36.   The network: 1.26 (page_two_parts3.txt).
(1) The bare formula as a program:  name argmax min(x_i, C_i)  for calm final states (top two at least 2 steps old, S > 0.2 M), with noise of 0, 0.03 M on each value: accuracy by beta.
    Guess before running: with a little noise the best beta is between 1.1 and 1.3.
(2) The real network: the ceiling's dip scaled by f in the final scores only (comparators' share of the clock's pattern, D left alone): accuracy by f and who is named instead.
(3) How the maximum's ceiling depends on M and S in the network: C_max - S = -p M - q (M - S), least squares, by age.
Output: page_depth.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

rng = np.random.default_rng(5); X = sample(300_000, seed=2201); X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; k = (S > .2) & (np.maximum(m, s) <= 7); X, m, s, S = X[k], m[k], s[k], S[k]; N = len(X); R = np.arange(N); d = np.arange(10)[None] - m[:, None]; out = [f"{N:,} final states"]
B = np.round(np.arange(.9, 1.65, .05), 2)
for phi in (42.75,):
    for noise in (0, .02, .04):
        row = []
        for b in B:
            r = np.minimum(X, 1 - b * (1 - S)[:, None] * np.cos(np.radians(phi) * d))[:, :8]; r = r + noise * rng.standard_normal(r.shape); a = r.argmax(1); row.append((np.mean(a == s), np.mean(a == m), np.mean((a != s) & (np.abs(s - m) == 1))))
        out.append(f"(1) formula, noise {noise:.2f} M:  beta    " + " ".join(f"{b:5.2f}" for b in B)); out.append("                         right   " + " ".join(f"{v[0]:.3f}" for v in row)); out.append("                         maximum " + " ".join(f"{v[1]:.3f}" for v in row)); out.append("        wrong, runner-up next to it " + " ".join(f"{v[2]:.3f}" for v in row)[0:]); out.append(f"        best beta {B[int(np.argmax([v[0] for v in row]))]:.2f}")
h = np.zeros((N, 16))
for t in range(10):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
o = [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); g = [i for i in range(13) if abs(abs(lam[i]) - .9509) < .003]; Q = np.zeros((16, 16)); Q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; C = [1, 6, 7, 8]; clock = (h @ Q.T)[:, C] @ U[:, C].T; sc = h @ U.T; row = []; F = (.6, .8, .9, 1., 1.1, 1.2, 1.4)
for f in F:
    a = (sc + (f - 1) * clock).argmax(1); row.append((np.mean(a == s), np.mean(a == m), np.mean((a != s) & (np.abs(s - m) == 1))))
out.append("(2) network, comparators' share of the clock in the final scores times f: " + " ".join(f"{f:5.1f}" for f in F)); out += [f"      {nm:62s} " + " ".join(f"{v[i]:.3f}" for v in row) for i, nm in enumerate(("right", "names the maximum", "wrong, runner-up next to the maximum"))]
out.append("(3) maximum's ceiling - S = -p M - q (M - S), by the maximum's age when read (states after 8 inputs plus one input 0; first version read it at the last step, which is wrong)")
X8 = sample(250_000, seed=2202)[:, :8]; X8 = X8[X8.max(1) > .3]; X8 = X8 / X8.max(1, keepdims=True); N = len(X8); R = np.arange(N); h = np.zeros((N, 16)); od = np.argsort(-X8, 1); m, s = od[:, 0], od[:, 1]; S = X8[R, s]
for t in range(8):
    h = np.maximum(X8[:, t, None] * w + h @ W.T, 0)
k = (S > .2) & (np.maximum(m, s) <= 5) & (h[:, [4, 5, 9]].sum(1) < 1e-9); g8 = np.maximum(h @ W.T, 0); y = (g8[:, C] @ U[:, C].T); y = (y[R, 1 + m] - y[:, 9]) / 61.8 - S; r = g8 @ U.T; r = (r[R, 1 + m] - r[:, 9]) / 61.8 - S
for nm, q in (("ceiling", y), ("remembered value", r)):
    for a in range(3, 9):
        i = k & (8 - m == a); A = -np.stack([np.ones(i.sum()), 1 - S[i]], 1); co = np.linalg.lstsq(A, q[i], rcond=None)[0]; out.append(f"    maximum's {nm:17s} age {a}: p = {co[0]:+.3f}, q = {co[1]:+.3f}, rms error {np.sqrt(np.mean((q[i] - A @ co) ** 2)):.3f}   (n {i.sum():,})")
txt = "\n".join(out); print(txt); (HERE / "page_depth.txt").write_text(txt + "\n", encoding="utf-8")
