"""Runner, 2026-12-30. For ../what_it_remembers.md: (1) p_n(a) = threshold of neuron n after a single 1 and a zeros, as a formula: c_n + A_n cos(42.75 deg (a - b_n)), three numbers per neuron, a = 1..8;
(2) the threshold law with that formula on natural states (rms error);  (3) the scrambling law on the figure's own numbers: change of r_i at a larger input against M - C_i;
(4) the two halves of the clock from a single 1: score at its place from the comparators and from the other neurons;  (5) the ceiling at the place farthest from the maximum.
Output: page_thresholds.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

om = np.radians(42.75); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); th = lambda h, n: -(h @ W[n]) / w[n]; NS = [1, 6, 7, 8, 4]; a = np.arange(1, 9); h = step(np.zeros((1, 16)), 1.); p, sc = {n: [] for n in NS}, []; C = [1, 6, 7, 8]; O = [q for q in range(16) if q not in C]
for k in range(1, 9):
    h = step(h, 0.); sc.append(((h[0, C] @ (U[9 - k] - U[:9 - k].mean(0) if k < 9 else U[9 - k])[C]) / 61.8, (h[0, O] @ (U[9 - k] - U[:9 - k].mean(0))[O]) / 61.8))
    for n in NS:
        p[n].append(th(h, n)[0])
out = ["(1) p_n(a), a = 1..8 zeros after a single 1, and the formula c + A cos(42.75 deg (a - b))"]; F = {}
for n in NS:
    y = np.array(p[n]); D = np.stack([np.ones(8), np.cos(om * a), np.sin(om * a)], 1); co = np.linalg.lstsq(D, y, rcond=None)[0]; A, b = np.hypot(co[1], co[2]), (np.degrees(np.arctan2(co[2], co[1])) / 42.75) % (360 / 42.75); F[n] = (co[0], A, b); out.append(f"    neuron {n}: " + " ".join(f"{v:5.2f}" for v in y) + f"    c = {co[0]:.2f}, A = {A:.2f}, b = {b:.1f};  rms error {np.sqrt(np.mean((y - D @ co) ** 2)):.3f}")
N = 100_000; X = sample(N, seed=2501)[:, :7]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); g = np.zeros((N, 16))
for t in range(7):
    g = step(g, X[:, t])
od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[np.arange(N), s]; aM = 6 - m; k = (S > .2) & (np.minimum(aM, 6 - s) >= 1); out.append("(2) law S + p_n(aM) (M - S) on states after 7 inputs, top two at least 1 step old, rms error in M: exact p | formula p")
for n in NS:
    c, A, b = F[n]; e1 = th(g, n) - (S + np.array([np.nan] + p[n])[aM] * (1 - S)); e2 = th(g, n) - (S + (c + A * np.cos(om * (aM - b))) * (1 - S)); out.append(f"    neuron {n}: {np.sqrt(np.mean(e1[k] ** 2)):.3f} | {np.sqrt(np.mean(e2[k] ** 2)):.3f}")
x = np.array([.8, -.5, .3, 1.2, -1., .9, -.7, 1.6]); out.append("(3) figure: change of r_i at a larger input (1.3 M), measured | M - C_i before")
for t in (4, 6, 8):
    h = np.zeros((1, 16))
    for v in x[:t]:
        h = step(h, v)
    q = step(h, 0.)[0]; r0 = ((U[9 - t:9] - U[9]) @ q) / 61.8; c0 = ((U[9 - t:9][:, C] - U[9, C]) @ q[C]) / 61.8; q1 = step(step(h, 1.3 * x[:t].max()), 0.)[0]; r1 = ((U[8 - t:8] - U[9]) @ q1) / 61.8; M = x[:t].max(); out.append(f"    after x_{t - 1}: measured " + " ".join(f"{v:+.2f}" for v in r1 - r0) + "   |   " + " ".join(f"{v:+.2f}" for v in M - c0))
out.append("(4) single 1: score at its place against the mean of the older, empty places, input units, from comparators / other neurons, 1..8 steps later: " + "  ".join(f"{u:+.2f}/{v:+.2f}" for u, v in sc))
txt = "\n".join(out); print(txt); (HERE / "page_thresholds.txt").write_text(txt + "\n", encoding="utf-8")
