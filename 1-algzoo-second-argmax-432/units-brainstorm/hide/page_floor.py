"""Runner, 2026-12-30. How far the floor moves after a new input x, read 0 to 4 steps later (low inputs in between), as a fraction of the way from the old floor to x.
Floor = the input above which neuron 5 answers one step later.   Output: page_floor.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import W, sample, w                                         # noqa: E402

rng = np.random.default_rng(1931); X = sample(150_000, seed=1931)[:, :6]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); z = np.zeros(N); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); h = np.zeros((N, 16))
for t in range(6):
    h = step(h, X[:, t])
od = np.argsort(-X, 1); S = X[np.arange(N), od[:, 1]]; aM = 5 - od[:, 0]; k0 = (S > .2) & (aM >= 1)


def floor(h):
    lo, hi = np.full(N, -.5), np.full(N, 6.)
    for _ in range(18):
        x = (lo + hi) / 2; on = step(step(h, x), z)[:, 5] > 0; hi, lo = np.where(on, x, hi), np.where(on, lo, x)
    return hi


F = floor(h); u = rng.random(N); out = [f"{k0.sum():,} states after 6 inputs, S > 0.2 M; fraction of the way from the old floor to x: median (slope through 0), 0 to 4 steps after x has been read"]
for nm, y, k in (("new runner-up, x = S + u (M - S)", S + u * (1 - S), k0), ("   maximum 1 to 4 steps old before", S + u * (1 - S), k0 & (aM <= 4)), ("   maximum 5 steps old before", S + u * (1 - S), k0 & (aM == 5)), ("between floor and runner-up", F + u * (S - F), k0 & (F < S - .05)), ("new maximum, 1.05 to 2 M: floor / old maximum", 1.05 + rng.random(N), k0), ("low input (0): change of the floor / M", z, k0)):
    g = step(h, y); row = []
    for d in range(5):
        f = floor(g); g = step(g, z); a, b = (f - F)[k], (y - F)[k]
        row.append(f"{np.median(f[k]):.3f}" if "maximum," in nm else f"{np.median(a):+.3f}" if "low" in nm else f"{np.median(a[b > .05] / b[b > .05]):.2f} ({(a * b).sum() / (b ** 2).sum():.2f})")
    out.append(f"{nm:50s} " + "   ".join(row))
txt = "\n".join(out); print(txt); (HERE / "page_floor.txt").write_text(txt + "\n", encoding="utf-8")
