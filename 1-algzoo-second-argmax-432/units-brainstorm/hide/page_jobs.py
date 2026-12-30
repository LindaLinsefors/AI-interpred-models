"""Runner, 2026-12-30. The job table of ../what_it_remembers.md: which group of modes does which job, on pairs of states the network can have.
A = a history of 9 inputs (top two at least 2 steps old, S > 0.2 M, no pulse of neurons 4, 5, 9), M = 1.  B = A with one thing changed.  Mixed state = A with ONE group of modes taken from B;
only pairs whose mixed state has no negative activity are used (separately for each cell).  Share of the behaviour that follows B: 0 = as in A, 1 = as in B.
Groups: values = level, runner;  list = short clock, 2nd and 3rd harmonic, alternating;  pointer = clock;  newest = echo, transient.
python -B page_jobs.py <seed>   ->  page_jobs_<seed>.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

seed, T, o = int(sys.argv[1]), 9, [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); Q = {}
for nm, r in {"values": (1.0099, .9735), "list": (.9370, .9283, .8373, .7350), "pointer": (.9509,), "newest": (.2310, .0010)}.items():
    g = [i for i in range(13) if min(abs(abs(lam[i]) - a) for a in r) < .003]; q = np.zeros((16, 16)); q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; Q[nm] = q
rng = np.random.default_rng(seed); X = sample(250_000, seed=seed)[:, :T]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]
S, third = X[R, s], np.maximum(X[R, od[:, 2]], 0); z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); base = (S > .2) & (np.maximum(m, s) <= T - 3)


def run(X):
    h = np.zeros((len(X), 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def sw(a, b):
    Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y


def beat(h):                                                             # smallest next input that is named
    lo, hi, b = np.full(len(h), -.5), np.full(len(h), 2.), h @ W.T
    for _ in range(15):
        x = (lo + hi) / 2; new = (np.maximum(b + x[:, None] * w, 0) @ U.T).argmax(1) == 9; hi, lo = np.where(new, x, hi), np.where(new, lo, x)
    return hi


after = lambda x: lambda h: (np.maximum(h @ W.T + x * w, 0) @ U.T).argmax(1) - (9 - T); now = lambda h: (h @ U.T).argmax(1) - (10 - T)
top = lambda h: -(h @ W[4]) / w[4]; kept = lambda h: (lambda g: (g[:, 8] - g[:, 9]) / 61.8)(np.maximum(h @ W.T, 0) @ U.T); quiet = lambda h: h[:, [4, 5, 9]].sum(1) < 1e-9
Y1 = X.copy(); Y1[R, m] = 1.25; d = np.where(R % 2, .15, -.15); Y2 = X.copy(); Y2[R, s] += d; X6, Y6 = X.copy(), X.copy(); X6[:, T - 1], Y6[:, T - 1] = rng.random(N) * .9 * S, rng.random(N) * .9 * S
hA = run(X); tests = [("the maximum's value (1 -> 1.25): threshold of neuron 4", hA, run(Y1), True, top, None), ("the runner-up's value (+-0.15): smallest next input that is named", hA, run(Y2), (S + d < .97) & (S + d > third + .03), beat, None)]
hB = run(sw(m, s)); tests += [("the two exchanged: named now", hA, hB, True, now, m), ("the two exchanged: named after a next input 1.5 M", hA, hB, True, after(1.5), s)]
tests += [("runner-up moved to another place: named now", hA, run(sw(s, low)), True, now, low), ("maximum moved to another place: named after 1.5 M", hA, run(sw(m, low)), True, after(1.5), low), ("the newest input's value: its remembered value one step later", run(X6), run(Y6), True, kept, None)]
SETS = [("values",), ("list",), ("pointer",), ("newest",), ("list", "pointer")]; out = [f"seed {seed};  share that follows B (number of pairs);  only pairs whose mixed state has no negative activity", f"{'changed in B: what is looked at':68s}" + "".join(f"{' + '.join(g):>18s}" for g in SETS) + "      all of B"]
for nm, a, b, ok, f, place in tests:
    k = np.flatnonzero(base & ok & quiet(a) & quiet(b)); a, b = a[k], b[k]; row = []
    for gs in SETS + [tuple(Q)]:
        h = a + (b - a) @ sum(Q[g] for g in gs).T; c = h.min(1) > -1e-3; h, a1, b1 = h[c], a[c], b[c]
        v = np.mean(f(h) == place[k][c]) if place is not None else (lambda p, q, r: ((r - p) * (q - p)).sum() / ((q - p) ** 2).sum())(f(a1), f(b1), f(h)); row.append(f"{v:5.2f} ({c.sum():6,d})")
    out.append(f"{nm:68s}" + "".join(f"{v:>18s}" for v in row))
k = np.flatnonzero(base & quiet(hA) & quiet(hB) & (S < .95)); a, b = hA[k], hB[k]; x = ((S + 1) / 2)[k][:, None]; row = []
for gs in SETS + [tuple(Q)]:
    h = a + (b - a) @ sum(Q[g] for g in gs).T; c = h.min(1) > -1e-3; row.append(f"{np.mean(after(x[c])(h[c]) == T):5.2f} ({c.sum():6,d})")
out.append(f"{'the two exchanged: a next input halfway between S and M is named':68s}" + "".join(f"{v:>18s}" for v in row)); out.append(f"{'   the same in A itself':68s}{np.mean(after(x)(a) == T):.2f}")
txt = "\n".join(out); print(txt); (HERE / f"page_jobs_{seed}.txt").write_text(txt + "\n", encoding="utf-8")
