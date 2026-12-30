"""Runner, 2026-12-30 (angles). One table: which group of modes does which job?   Our network, four groups:
    values  = level, runner (2 numbers)    pointer = clock (2)    list = short clock, 2nd, 3rd harmonic, alternating (7)    newest = transient, echo (2)

A = a history of 9 inputs (S > 0.2 M, top two at least 2 steps old, no pulse).  B = A with ONE thing changed.  Take a set of groups from B, the rest from A, and measure the behaviour the
change is about, as a share: 0 = as in A, 1 = as in B.
  1 the runner-up's value  S +- 0.15 M                          x* = smallest next input that is named (regression share)
  2 the maximum's value    M -> 1.25 M                          x_max = smallest next input that fires neuron 4 (regression share)
  3 which of the two is the maximum: the two exchanged          share of pairs that give B's answer, now: B's runner-up is named; then: after a next input of 1.5 M, B's maximum is named
  4 the runner-up's place: exchanged with a lower old input     the same two questions (then: the maximum, same place in A and B)
  5 the maximum's place:   exchanged with a lower old input     the same two questions (now: the runner-up, same place in A and B)
  6 the newest input: another value between 0 and 0.9 S         its remembered value after one more input of 0 (regression share)
All 16 sets of groups; printed: each group alone, all but that group, and the smallest set that reaches 90% of 'all'.
Predictions: 1 values 0.7 + list 0.3;  2 values 1;  3 pointer 0.9 (now and then together: FAILED, 0.00; hence now and then apart);  4 list 0.8;  5 needs pointer and list;  6 newest 1.
Output: runner_jobs.txt  (second seed: runner_jobs_seed<k>.txt with an argument)"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1401; T, o = 9, [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V)
GROUPS = {"values": (1.0099, .9735), "pointer": (.9509,), "list": (.9370, .9283, .8373, .7350), "newest": (.2310, .0010)}; Q = []
for r in GROUPS.values():
    g = [i for i in range(13) if min(abs(abs(lam[i]) - a) for a in r) < .003]; q = np.zeros((16, 16)); q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; Q.append(q)
names, SUB = list(GROUPS), (np.arange(16)[:, None] >> np.arange(4)) & 1; rng = np.random.default_rng(seed); X = sample(70_000, seed=seed)[:, :T]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N)
od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S, Th = X[R, s], np.maximum(X[R, od[:, 2]], 0); z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); base = (S > .2) & (np.maximum(m, s) <= T - 3)


def run(X):
    h = np.zeros((len(X), 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def swap(a, b):
    Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y


def xstar(h):
    lo, hi, b = np.full(len(h), -.5), np.full(len(h), 2.), h @ W.T
    for _ in range(16):
        x = (lo + hi) / 2; new = (np.maximum(b + x[:, None] * w, 0) @ U.T).argmax(1) == 9; hi, lo = np.where(new, x, hi), np.where(new, lo, x)
    return hi


xmax = lambda h: -(h @ W[4]) / w[4]
kept = lambda h: (lambda g: (g[:, 8] - g[:, 9]) / 61.8)(np.maximum(h @ W.T, 0) @ U.T)
isnow = lambda p: lambda h: (h @ U.T).argmax(1) == p + 10 - T
isthen = lambda p: lambda h: (np.maximum(h @ W.T + 1.5 * w, 0) @ U.T).argmax(1) == p + 9 - T
hA = run(X); quiet = lambda h: h[:, [4, 5, 9]].sum(1) < 1e-9; out, tests = [], []
Y = X.copy(); d = np.where(R % 2, .15, -.15); Y[R, s] += d; tests.append(("1 runner-up's value", Y, (S + d < .97) & (S + d > Th + .03), xstar, None))
Y = X.copy(); Y[R, m] = 1.25; tests.append(("2 maximum's value", Y, True, xmax, None)); tests += [(f"{nm}: {q}", swap(*e), True, None, (kind, pl[i])) for nm, e, pl in (("3 exchanged", (m, s), (m, s)), ("4 runner-up's place", (s, low), (low, m)), ("5 maximum's place", (m, low), (s, low))) for i, (q, kind) in enumerate((("now", isnow), ("then", isthen)))]
Y = X.copy(); Y[:, T - 1] = rng.random(N) * .9 * S; X6 = X.copy(); X6[:, T - 1] = rng.random(N) * .9 * S; tests.append(("6 newest input", Y, True, kept, None)); rows = []
for nm, Y, ok, val, places in tests:
    a0 = run(X6) if nm[0] == "6" else hA; b0 = run(Y); k = np.flatnonzero(base & ok & quiet(a0) & quiet(b0)); A, D = a0[k], [(b0[k] - a0[k]) @ q.T for q in Q]; res = []
    f = val if val else places[0](places[1][k]); fa, fb = f(A).astype(float), f(b0[k]).astype(float)
    for c in SUB:
        v = f(A + sum(x * y for x, y in zip(c, D))).astype(float); res.append(((v - fa) * (fb - fa)).sum() / ((fb - fa) ** 2).sum() if val else v.mean())
    res = np.array(res); full = res[15]; small = min((i for i in range(16) if res[i] >= .9 * full), key=lambda i: (SUB[i].sum(), -res[i]))
    rows.append(f"{nm:24s} {len(k):7,d}   " + "  ".join(f"{res[1 << i]:+6.2f} " for i in range(4)) + "   |  " + "  ".join(f"{res[15 ^ (1 << i)]:+6.2f} " for i in range(4)) + f"   |  {full:5.2f}  {res[0]:5.2f}   |  " + " + ".join(names[i] for i in range(4) if SUB[small, i]) + f" ({res[small]:.2f})")
out = [f"seed {seed};  share of the behaviour that follows B", f"{'changed in B':24s} {'pairs':>7s}   only this group from B:                |  all but this group from B:            |    all   none   |  smallest set with 90% of 'all'", f"{'':34s} " + "  ".join(f"{n:7s}" for n in names) + "    |  " + "  ".join(f"{n:7s}" for n in names)] + rows
txt = "\n".join(out); print(txt); (HERE / f"runner_jobs{'' if seed == 1401 else f'_seed{seed}'}.txt").write_text(txt + "\n", encoding="utf-8")
