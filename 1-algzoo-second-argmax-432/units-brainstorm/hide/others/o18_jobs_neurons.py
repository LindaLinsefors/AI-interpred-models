"""Runner, 2026-12-30 (angles). Step 18: control for ../runner_jobs.py.   python -B o18_jobs_neurons.py <net index>
The four place jobs, for every subset of the 13 non-detector NEURONS (8192): best subset of each size, chosen on half of the pairs, scored on the other half.
    exchanged now / then,  runner-up's place now,  maximum's place then      (share of pairs that give B's answer with only this subset taken from B)
Ours, by modes: list (7 numbers) 0.90 / -, pointer (2 numbers) - / 1.00;  list 0.92;  pointer + list (9 numbers) 0.97.
Guess: ours: 2 neurons under 0.3 for 'exchanged then', 7 neurons 0.65 for the two 'now' jobs.   Net 574: a pointer of 3 to 5 neurons (8, 9, 11, 5) at 0.9.
Output: o18_jobs_neurons_<index>.txt"""
import sys

import numpy as np

from nets import HERE, load

j = int(sys.argv[1]); P = load(); w, W, U = P["w"][j], P["W"][j], P["U"][j]; T, n = 9, 2400; rng = np.random.default_rng(109); X = rng.standard_normal((60_000, T)); X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N)


def run(X):
    h = np.zeros((len(X), 16))
    for t in range(T):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


def swap(a, b):
    Y = X.copy(); Y[R, a], Y[R, b] = X[R, b], X[R, a]; return Y


od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; z = rng.random((N, T)); z[R, m] = z[R, s] = -1; z[:, T - 2:] = -1; low = z.argmax(1); hA = run(X)
det = (w ** 2 / (w ** 2 + (hA @ W.T).var(0)) > .05) & (w > 0)
if j == 0:
    det[[5, 9]] = True
o = np.flatnonzero(~det); K = len(o); SUB = ((np.arange(2 ** K)[:, None] >> np.arange(K)) & 1).astype(np.float32); size = SUB.sum(1); out = [f"net {j} ({P['acc'][j]:.3f}); detectors left out: {np.flatnonzero(det)};  best subset of each size, share of pairs that give B's answer"]
for nm, Y, q, p in (("exchanged: now", swap(m, s), "now", m), ("exchanged: then", swap(m, s), "then", s), ("runner-up's place: now", swap(s, low), "now", low), ("maximum's place: then", swap(m, low), "then", low)):
    hB = run(Y); k = np.flatnonzero((S > .2) & (np.maximum(m, s) <= T - 3) & (hA[:, det].sum(1) < 1e-6) & (hB[:, det].sum(1) < 1e-6))[:n]; A, D = hA[k].astype(np.float32), (hB - hA)[k][:, o].astype(np.float32); half = np.arange(len(k)) % 2 == 0; ok = np.zeros((2 ** K, len(k)), bool)
    if q == "now":
        b0, C, row = A @ U.T, U[:, o].T, p[k] + 10 - T
    else:
        b0, C, row = A @ W.T + 1.5 * w, W[:, o].T, p[k] + 9 - T
    b0, C = b0.astype(np.float32), C.astype(np.float32)
    for a in range(0, 2 ** K, 128):
        v = b0 + (SUB[a:a + 128, None, :] * D[None]) @ C
        if q == "then":
            v = np.maximum(v, 0) @ U.T.astype(np.float32)
        ok[a:a + 128] = v.argmax(-1) == row
    sc = ok[:, half].mean(1); out.append(f"  {nm} (all swapped {ok[-1, ~half].mean():.2f})")
    for g in range(1, K):
        i = np.flatnonzero(size == g); b = i[sc[i].argmax()]; out.append(f"      {g:2d}: {ok[b, ~half].mean():.2f}   " + " ".join(str(o[c]) for c in range(K) if SUB[b, c]))
txt = "\n".join(out); print(txt); (HERE / f"o18_jobs_neurons_{j}.txt").write_text(txt + "\n", encoding="utf-8")
