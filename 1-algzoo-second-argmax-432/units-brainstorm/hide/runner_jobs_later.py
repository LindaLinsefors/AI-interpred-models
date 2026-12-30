"""Runner, 2026-12-30 (angles). Do the four parts keep their meaning from step to step (Linda's criterion: a unit means the same thing at every step)?

As runner_jobs.py (parts from history B put into A's state), but the swap is made after 7 inputs and the question is asked k = 0, 1, 2 steps later: the network first reads k real low
inputs (the same for A and B, below 0.5 S), then 'now' and 'then' (next input 1.5 M) are read.
Also the other way round: is what is swapped in at the start still in the same part later?  Part g of the mixed state after k steps against part g of B run k steps (and against A):
    kept = 1 - |part_g(mixed) - part_g(B)|^2 / |part_g(A) - part_g(B)|^2.
Guess: jobs lose under 0.1 in two steps; kept above 0.9 for the pointer, 0.8 for the list.
Output: runner_jobs_later.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

T, o = 7, [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); GROUPS = {"values": (1.0099, .9735), "pointer": (.9509,), "list": (.9370, .9283, .8373, .7350), "newest": (.2310, .0010)}; Q = []
for r in GROUPS.values():
    g = [i for i in range(13) if min(abs(abs(lam[i]) - a) for a in r) < .003]; q = np.zeros((16, 16)); q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; Q.append(q)
rng = np.random.default_rng(1601); X = sample(120_000, seed=1601)[:, :T]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]
z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); base = (S > .2) & (np.maximum(m, s) <= T - 3); later = rng.uniform(-1, .5, (N, 2)) * S[:, None]
step = lambda h, x: np.maximum(np.asarray(x)[:, None] * w + h @ W.T, 0)


def run(X):
    h = np.zeros((N, 16))
    for t in range(T):
        h = step(h, X[:, t])
    return h


def sw(a, b):
    Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y


now = lambda h, k: (h @ U.T).argmax(1) - (10 - T - k); then = lambda h, k: (np.maximum(h @ W.T + 1.5 * w, 0) @ U.T).argmax(1) - (9 - T - k)
hA, quiet, out = run(X), lambda h: h[:, [4, 5, 9]].sum(1) < 1e-9, ["share of pairs with B's answer, k low inputs after the swap (after 7 inputs)", f"{'':28s}  k   everything from B |   values   pointer   list    newest   pointer + list"]
for nm, Y, q, p in (("exchanged: now", sw(m, s), now, m), ("exchanged: then", sw(m, s), then, s), ("runner-up's place: now", sw(s, low), now, low), ("maximum's place: then", sw(m, low), then, low)):
    B = run(Y); i = np.flatnonzero(base & quiet(hA) & quiet(B)); a, b, x = hA[i], B[i], later[i]; mix = [b] + [a + (b - a) @ sum(Q[g] for g in S).T for S in ((0,), (1,), (2,), (3,), (1, 2))]
    for k in range(3):
        out.append(f"{nm:28s}  {k}        {np.mean(q(mix[0], k) == p[i]):.2f}          |    " + "     ".join(f"{np.mean(q(h, k) == p[i]):.2f}" for h in mix[1:]))
        if k < 2:
            mix = [step(h, x[:, k]) for h in mix]
B = run(sw(m, s)); i = np.flatnonzero(base & quiet(hA) & quiet(B)); a, b, x = hA[i], B[i], later[i]; out += ["", "exchanged: is a part that was swapped in still itself later? kept (1 = part of B, 0 = part of A), and leaking (change of the other parts / change of this part, in the state's length)"]
mix = [a + (b - a) @ q.T for q in Q]; A2, B2 = a, b
for k in range(3):
    out.append(f"    k = {k}:  " + "   ".join(f"{n} {1 - (((h - B2) @ q.T) ** 2).sum() / (((A2 - B2) @ q.T) ** 2).sum():.2f} (leak {np.sqrt((((h - A2) - (h - A2) @ q.T) ** 2).sum() / (((h - A2) @ q.T) ** 2).sum()):.2f})" for n, q, h in zip(GROUPS, Q, mix)))
    if k < 2:
        A2, B2 = step(A2, x[:, k]), step(B2, x[:, k]); mix = [step(h, x[:, k]) for h in mix]
txt = "\n".join(out); print(txt); (HERE / "runner_jobs_later.txt").write_text(txt + "\n", encoding="utf-8")
