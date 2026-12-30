"""Runner, 2026-12-30. Does the ceiling's shape really come from the clock mode?   ceiling_i - mean over the old places, split by the part of the state (modes on the comparators) it comes from:
share = Cov(part, whole) / Var(whole);  and the error if only the clock's part is kept.   States after 8 inputs, top two at least 2 steps old, S > 0.2 M.   Output: page_ceiling_modes.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

n = 8; X = sample(150_000, seed=2301)[:, :n]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); h = np.zeros((N, 16))
for t in range(n):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; k = (X[R, s] > .2) & (np.maximum(m, s) <= n - 3) & (h[:, [4, 5, 9]].sum(1) < 1e-9); g = np.maximum(h @ W.T, 0)[k]; m = m[k]
o = [q for q in range(16) if q not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); C = [1, 6, 7, 8]; D = (U[1:1 + n - 1] - U[9])[:, C] / 61.8; names = {"values": (1.0099, .9735), "short clock": (.7350,), "2nd harmonic": (.9370,), "alternating": (.9283,), "3rd harmonic": (.8373,), "clock": (.9509,), "newest": (.2310, .0010)}; c = g[:, C] @ D.T; out = [f"{len(g):,} states;  ceiling at the places of the {n - 1} inputs that are 2 or more steps old"]
dm = lambda a: a - a.mean(1, keepdims=True); tot = dm(c); keep = None
for nm, r in names.items():
    i = [j for j in range(13) if min(abs(abs(lam[j]) - a) for a in r) < .003]; Q = np.zeros((16, 16)); Q[np.ix_(o, o)] = (V[:, i] @ L[i]).real; p = dm((g @ Q.T)[:, C] @ D.T); out.append(f"    {nm:14s} share of the ceiling's variation over the places {np.sum(p * tot) / np.sum(tot ** 2):+.3f}   (own size {np.sqrt(np.mean(p ** 2)):.3f} M, whole {np.sqrt(np.mean(tot ** 2)):.3f} M;  left if only this is kept {np.sum((tot - p) ** 2) / np.sum(tot ** 2):.3f})")
txt = "\n".join(out); print(txt); (HERE / "page_ceiling_modes.txt").write_text(txt + "\n", encoding="utf-8")
