"""Runner, 2026-12-30. Our network's mistakes are near ties (runner_mistakes_resolution).  Are they accidents of its weights, or does every network of this kind fail on the same sequences?
Same sequences (S > 0) for ours and the 28 best others.  Joint mistakes observed against expected if two networks failed independently given how close the tie is (30 bins of distance to the nearest rival, which rival, what the last input is).
Also: a vote of the 28 others on our mistakes.   Guess: ratio 1.0 to 1.5; the majority of the others is right in at least 70% of our mistakes.   Output: o26_same_mistakes.txt"""
import sys

import numpy as np

from nets import HERE, load

P = load(); best = [i for i in np.argsort(-P["acc"]) if P["acc"][i] >= .95 and i != 0 and i != 1][:28]; ids = [0] + best; SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 26; N = 200_000; X = np.random.default_rng(SEED).standard_normal((N, 10)); X = X[np.sort(X, 1)[:, -2] > 0]; N = len(X); A = np.zeros((len(ids), N), np.int8)
for q, i in enumerate(ids):
    h = np.zeros((N, 16))
    for t in range(10):
        h = np.maximum(X[:, t:t + 1] * P["w"][i] + h @ P["W"][i].T, 0)
    A[q] = (h @ P["U"][i].T).argmax(1)
od = np.argsort(-X, 1); s = np.take_along_axis(X, od, 1); y = od[:, 1]; B = A != y; gT, gM = (s[:, 1] - np.maximum(s[:, 2], 0)) / s[:, 0], (s[:, 0] - s[:, 1]) / s[:, 0]; near = np.minimum(gT, gM); last = np.minimum(np.argsort(od, 1)[:, 9], 3)
edge = np.quantile(near, np.linspace(0, 1, 31)[1:-1]); edge = np.concatenate([[.0025, .005, .0075, .01, .015, .02, .03, .04, .05, .07, .1], edge[edge > .1]]); key = np.digitize(near, edge) * 8 + (gM < gT) * 4 + last; nk = key.max() + 1; cnt = np.bincount(key, minlength=nk); rate = np.array([np.bincount(key, b, minlength=nk) for b in B]) / np.maximum(cnt, 1)
J = B.astype(np.float32) @ B.T.astype(np.float32); same = np.array([[np.sum(B[a] & (A[a] == A[b])) for b in range(len(ids))] for a in range(len(ids))]); Ex = (rate * cnt) @ rate.T; ratio = J / Ex; iu = np.triu_indices(len(ids), 1); oth = [(a, b) for a, b in zip(*iu) if a > 0]
r0, ro = ratio[0, 1:], np.array([ratio[a, b] for a, b in oth]); f = lambda v: f"{np.median(v):.2f} [{np.min(v):.2f}, {np.max(v):.2f}]"
out = [f"{N:,} sequences with S > 0; ours {1 - B[0].mean():.4f}, the 28 others {1 - B[1:].mean(1).max():.4f} to {1 - B[1:].mean(1).min():.4f}", f"both wrong, observed / expected from the tie alone:  ours with each other {f(r0)};  two others {f(ro)}",
       f"when ours is wrong, another one is wrong too in {np.median(J[0, 1:] / B[0].sum()):.2f} (median), with the same answer in {np.median(same[0, 1:] / B[0].sum()):.2f};  expected from the tie alone {np.median(Ex[0, 1:] / B[0].sum()):.2f}"]
v = np.array([np.bincount(A[1:, j], minlength=10).argmax() for j in np.flatnonzero(B[0])]); out.append(f"majority of the 28 others on our {B[0].sum():,} mistakes: right in {np.mean(v == y[B[0]]):.2f}, our wrong answer in {np.mean(v == A[0, B[0]]):.2f}")
va = np.zeros(N, int); C = np.zeros((N, 10), np.int16); [np.add.at(C, (np.arange(N), A[q]), 1) for q in range(1, len(ids))]; va = C.argmax(1); out.append(f"accuracy of that majority on all of them: {np.mean(va == y):.4f};  its mistakes have a rival within 0.02 M in {np.mean(near[va != y] < .02):.2f}")
txt = "\n".join(out); print(txt); (HERE / f"o26_same_mistakes{'' if SEED == 26 else '_' + str(SEED)}.txt").write_text(txt + "\n", encoding="utf-8")
