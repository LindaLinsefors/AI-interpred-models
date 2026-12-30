"""Runner, 2026-12-30 (angles). Juniper's break (juniper_43: next input BETWEEN runner-up and maximum) on pairs whose mixed state has no negative activity, i.e. a state the network could have.
The two largest exchanged (B), only some groups from B; next input S + u (M - S); right answer in A and in B: the new input.   Also: who is named instead, and does it depend on the ages?
Guess: the break stays (pointer only and list only name the new input in under 0.75 at u = 0.5).
Output: runner_jobs_between.txt"""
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
X = sample(200_000, seed=1811)[:, :T]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; base = (S > .2) & (np.maximum(m, s) <= T - 3)


def run(X):
    h = np.zeros((N, 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


Y = X.copy(); Y[R, m], Y[R, s] = X[R, s], X[R, m]; hA, hB = run(X), run(Y); quiet = lambda h: h[:, [4, 5, 9]].sum(1) < 1e-9; i = np.flatnonzero(base & quiet(hA) & quiet(hB) & (S < .95)); a, b, S, m, s = hA[i], hB[i], S[i], m[i], s[i]
ans = lambda h, x: (np.maximum(h @ W.T + x[:, None] * w, 0) @ U.T).argmax(1) - (9 - T)                                    # place named; T = the new input
out = [f"{len(i):,} calm pairs;  share in which the new input S + u (M - S) is named  (all pairs, unclipped | all, clipped | pairs without negatives)", f"{'from B':18s}" + "".join(f"      u = {u:.2f}             " for u in (.25, .5, .75)) + "   no negatives in"]
for gs in ((), ("values",), ("newest",), ("pointer",), ("list",), ("pointer", "list"), ("values", "pointer", "list", "newest")):
    h = a + sum(((b - a) @ Q[g].T for g in gs), np.zeros_like(a)); ok = h.min(1) > -1e-3; row = []
    for u in (.25, .5, .75):
        x = S + u * (1 - S); row.append(f"{np.mean(ans(h, x) == T):.2f} | {np.mean(ans(np.maximum(h, 0), x) == T):.2f} | {np.mean((ans(h, x) == T)[ok]):.2f}")
    out.append(f"{' + '.join(gs) or 'nothing':18s}" + "      ".join(row) + f"         {ok.mean():.2f}")
out += ["", "pairs without negatives, u = 0.5: by how far the two largest are apart (steps) and who is named instead of the new input (A's maximum / A's runner-up)"]
x = S + .5 * (1 - S)
for g in ("pointer", "list"):
    h = a + (b - a) @ Q[g].T; ok = h.min(1) > -1e-3; an = ans(h, x); d = np.abs(m - s); out.append(f"    {g:8s} from B:  " + "   ".join(f"{k}: {np.mean((an == T)[ok & (d == k)]):.2f} ({np.mean((an == m)[ok & (d == k)]):.2f} / {np.mean((an == s)[ok & (d == k)]):.2f}, n {np.sum(ok & (d == k)):,})" for k in range(1, 7)))
txt = "\n".join(out); print(txt); (HERE / "runner_jobs_between.txt").write_text(txt + "\n", encoding="utf-8")
