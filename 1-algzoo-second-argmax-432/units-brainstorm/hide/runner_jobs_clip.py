"""Runner, 2026-12-30 (angles). Why Kestrel's 'exchange: now' (list 0.73, pointer 0.25; Fresh eyes/hide/e66) differs from mine (0.90, 0.00; runner_jobs.txt):
Kestrel sets negative activities of the mixed state to 0, I leave them.  Neither is clean: the first misses its target, the second reads states the network cannot have.
So also: only pairs whose mixed state has no negative activity (a state the network could have), where the two agree by construction.   Same pairs as runner_jobs.py, rows 3 to 5.
Guess: on those pairs the unclipped numbers hold (list 0.9, pointer 0.0), so clipping made the difference; at least 5% of the pairs qualify.
Output: runner_jobs_clip.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

T, o = 9, [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V)
GROUPS = {"values": (1.0099, .9735), "pointer": (.9509,), "list": (.9370, .9283, .8373, .7350), "newest": (.2310, .0010)}; Q = {}
for nm, r in GROUPS.items():
    g = [i for i in range(13) if min(abs(abs(lam[i]) - a) for a in r) < .003]; q = np.zeros((16, 16)); q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; Q[nm] = q
rng = np.random.default_rng(1801); X = sample(400_000, seed=1801)[:, :T]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]
z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); base = (S > .2) & (np.maximum(m, s) <= T - 3)


def run(X):
    h = np.zeros((N, 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def sw(a, b):
    Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y


now = lambda h: (h @ U.T).argmax(1) - (10 - T); then = lambda h: (np.maximum(h @ W.T + 1.5 * w, 0) @ U.T).argmax(1) - (9 - T)
hA = run(X); quiet = lambda h: h[:, [4, 5, 9]].sum(1) < 1e-9
out = ["share of pairs with B's answer; three ways to treat negative activities of the mixed state (lead = M - S, median of the pairs, M = 1)",
       f"{'':26s}{'only from B':15s}  unclipped   clipped at 0   |  pairs without negatives: share of all   unclipped = clipped   (lead)   | unclipped on the rest, clipped on the rest (lead)"]
for nm, Y, q, p in (("exchanged: now", sw(m, s), now, m), ("exchanged: then", sw(m, s), then, s), ("runner-up's place: now", sw(s, low), now, low), ("maximum's place: then", sw(m, low), then, low)):
    B = run(Y); i = np.flatnonzero(base & quiet(hA) & quiet(B)); a, b = hA[i], B[i]; lead = 1 - S[i]
    for gs in (("list",), ("pointer",), ("pointer", "list"), ("values",), ("newest",)):
        h = a + sum((b - a) @ Q[g].T for g in gs); ok = h.min(1) > -1e-3; hit = lambda h, k: np.mean((q(h) == p[i])[k]) if k.any() else np.nan; c = np.maximum(h, 0); al = np.ones(len(i), bool)
        out.append(f"{nm:26s}{' + '.join(gs):15s}    {hit(h, al):.2f}         {hit(c, al):.2f}        |            {ok.mean():.3f} ({ok.sum():6,d})               {hit(h, ok):.2f}            {np.median(lead[ok]) if ok.any() else np.nan:.2f}   |   {hit(h, ~ok):.2f}   {hit(c, ~ok):.2f}   ({np.median(lead[~ok]):.2f})")
out += ["", "the same, exchanged: now, by the size of the lead (list only, pointer only): unclipped | clipped | without negatives (number)"]
B = run(sw(m, s)); i = np.flatnonzero(base & quiet(hA) & quiet(B)); a, b = hA[i], B[i]; lead = 1 - S[i]
for lo, hi in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .8)):
    k = (lead >= lo) & (lead < hi); r = []
    for g in ("list", "pointer"):
        h = a[k] + (b - a)[k] @ Q[g].T; ok = h.min(1) > -1e-3; f = lambda v, z: np.mean((now(v) == m[i][k])[z]) if z.any() else np.nan; al = np.ones(k.sum(), bool); r.append(f"{g} {f(h, al):.2f} | {f(np.maximum(h, 0), al):.2f} | {f(h, ok):.2f} ({ok.sum():5,d})")
    out.append(f"    lead {lo:.2f} to {hi:.2f}:  {k.sum():7,d} pairs     " + "        ".join(r))
txt = "\n".join(out); print(txt); (HERE / "runner_jobs_clip.txt").write_text(txt + "\n", encoding="utf-8")
