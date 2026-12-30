"""Runner, 2026-12-30 (units brainstorm, round 3). Two of Juniper's new claims, recomputed without Juniper's scripts.

(A) 'Every reader sees S + (M - S) p(age of the maximum)', p = what that reader gets from a lone 1 of that age (one run of the
    network, nothing fitted).  Readers: neuron 2; the thresholds of neurons 4, 1, 6, 7, 8 for the next input; the level coordinate;
    the maximum's remembered value (linear reading).  Share of the reader's variance left by this formula, by M alone (times the best
    constant) and by a free fit a M + b S; rms error in units of M.
    Juniper: neuron 2 leaves 0.7%, against 3.5% for M.
(B) Neuron 5 one step after x_t:  pre-activation = 0.311 (59.9 x_t - E),  E = score of x_t's place minus the newest place at step
    t + 1 if neuron 5 stayed silent and x_(t+1) = 0.   Regression of the pre-activation on x_t and E, x_t < S.  Then the point of it:
    the pulse adds (points per unit of neuron 5) x 0.311 = ? times the difference.
Natural N(0,1) sequences, 4..9 inputs read, S > 0.2 M (previous-step M, S for neuron 2, which lags one step).
Output: runner_check_juniper2.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402
from modes import LEFT, ORD                                             # noqa: E402

Us, K = U[::-1], 61.8
READERS = {"neuron 2, one step later": lambda h: np.maximum(h @ W.T, 0)[:, 2],
           **{f"threshold of neuron {n}": (lambda h, n=n: -(h @ W[n]) / w[n]) for n in (4, 1, 6, 7, 8)},
           "level coordinate, one step later": lambda h: np.maximum(h @ W.T, 0)[:, ORD] @ np.real(LEFT["level"])}


def z(h):
    return np.maximum(h @ W.T, 0) @ Us.T


lone = [np.maximum(w, 0)[None]]                                          # lone[a] = state when the 1 is a steps old
for _ in range(9):
    lone.append(np.maximum(lone[-1] @ W.T, 0))
data = []
for t in range(4, 10):
    X = sample(60_000, seed=1410 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    od = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, od[:, 0]], X[R, od[:, 1]]; k = S > 0.2 * M
    data.append((h[k], M[k], S[k], (t - 1 - od[:, 0])[k], X[k]))
M, S, a = (np.concatenate([d[i] for d in data]) for i in (1, 2, 3))
two = np.zeros((1, 16))                                                   # scale: value of the reader for equal inputs (many 1s)
for _ in range(6):
    two = np.maximum(w + two @ W.T, 0)
out = [f"(A) n = {len(M):,}.  reader = q [S + (M - S) p(age)], q = its value when all inputs are 1; p from one lone 1, ages 0..8",
       "    reader                             q      p by age of the maximum                                      variance left: this | M alone | free a M + b S    rms error / M"]
for name, f in READERS.items():
    y = np.concatenate([f(d[0]) for d in data]); q = f(two)[0]; p = np.array([f(l)[0] for l in lone])[:9] / q
    g = q * (S + (M - S) * p[a]); v = lambda e: np.var(e) / np.var(y)
    c1 = (y @ M) / (M @ M); co = np.linalg.lstsq(np.c_[M, S], y, rcond=None)[0]
    out.append(f"    {name:32s} {q:6.2f}   " + " ".join(f"{u:+.2f}" for u in p) + f"     {v(y - g):.4f} | {v(y - c1 * M):.4f} | {v(y - np.c_[M, S] @ co):.4f}      {np.sqrt(np.mean(((y - g) / q / M) ** 2)):.3f}")
r = np.concatenate([((z(d[0])[np.arange(len(d[1])), d[3] + 1] if (d[3] + 1 <= 9).all() else np.where(d[3] + 1 <= 9, z(d[0])[np.arange(len(d[1])), np.minimum(d[3] + 1, 9)], np.nan)) - z(d[0])[:, 0]) / K for d in data])
pr = np.array([(z(l)[0, i + 1] - z(l)[0, 0]) / K if i + 1 <= 9 else np.nan for i, l in enumerate(lone)])[:9]
ok = np.isfinite(r); g = S + (M - S) * pr[a]
out.append(f"    {'maximum, remembered value':32s}   1.00   " + " ".join(f"{u:+.2f}" for u in pr) + f"     {np.var((r - g)[ok]) / np.var(r[ok]):.4f} |        |              {np.sqrt(np.mean(((r - g) / M)[ok] ** 2)):.3f}   (median error {np.median(((r - g) / M)[ok]):+.3f}: the conflicts)")

xs, es, ps, own = [], [], [], []
for h, m, s, _, X in data[:-1]:
    x = X[:, -1]; k = x < s; pre = (h @ W.T)[:, 5]; h1 = np.maximum(h @ W.T, 0); silent = h1.copy(); silent[:, 5] = 0
    zz = silent @ Us.T; xs.append(x[k]); es.append((zz[:, 1] - zz[:, 0])[k]); ps.append(pre[k]); own.append((h1 @ Us.T)[k][:, 1] - (h1 @ Us.T)[k][:, 0])
x, E, pre, ow = map(np.concatenate, (xs, es, ps, own))
co, *_ = np.linalg.lstsq(np.c_[x, E], pre, rcond=None); fit = np.c_[x, E] @ co
gain = Us[1, 5] - Us[0, 5]
out += ["", f"(B) n = {len(x):,} steps with x_t below the runner-up:  pre-activation of neuron 5 = {co[0]:.2f} x_t {co[1]:+.3f} E = {-co[1]:.3f} ({-co[0] / co[1]:.1f} x_t - E);  R2 {1 - np.var(pre - fit) / np.var(pre):.4f}   (Juniper: 0.311 (59.9 x_t - E), 0.998)",
        f"    one unit of neuron 5 is worth {gain:.2f} points to the input's own place against the newest place, so the pulse adds {gain * -co[1]:.2f} x (59.9 x_t - E)+   (Juniper: 1.19)",
        f"    check, only inputs that fire neuron 5 (n = {(pre > 0).sum():,}): score of the place with the pulse minus 59.9 x_t: median {np.median((ow + co[0] / co[1] * x)[pre > 0]):+.2f} points, 10-90% [{np.quantile((ow + co[0] / co[1] * x)[pre > 0], .1):+.2f}, {np.quantile((ow + co[0] / co[1] * x)[pre > 0], .9):+.2f}] (62 points = 1 input unit)"]
txt = "\n".join(out); print(txt); (HERE / "runner_check_juniper2.txt").write_text(txt + "\n", encoding="utf-8")
