"""Runner, 2026-12-30. Runner-up or third, continued (runner_mistakes_pairs: separate errors fail).  The error of the difference e = (g_S - g_T) - (S - T), in M, near a tie (S - T < 0.15 M).
Predictions from the places and the three values:  (a) slices, nothing fitted: scores = (M - S) v(1 at m) + (S - T) v(1 at m, s) + T v(1 at m, s, t), v = the network's scores on ones and zeros;
(b) table: per triple of places a linear function of S and T, fitted on another sample.
And: where are the mistakes?  Share of wrong answers among near ties by who is old and who is young.
Guess: (b) finds 55% (all the top three alone can do), (a) 30 to 40%, not better than noise.   Output: runner_mistakes_triples.txt"""
import numpy as np

from runner_mist_common import E, HERE, data, run, val

one = lambda *q: (lambda Y: (Y.__setitem__((0, list(q)), 1.), run(Y)[0])[1])(np.zeros((1, 10)))
X, od, srt, h, bad = data(2305); m, s, t = od.T[:3]; S, T = srt[:, 1], srt[:, 2]; real = val(h, s) - val(h, t); c = S - T < .15; e = real - (S - T)
v1 = np.array([one(i) @ E.T for i in range(10)]); v2 = np.zeros((10, 10, 9)); v3 = np.zeros((10, 10, 10, 9))
for i in range(10):
    for j in range(10):
        if i != j:
            v2[i, j] = one(i, j) @ E.T
            for k in range(10):
                if k not in (i, j):
                    v3[i, j, k] = one(i, j, k) @ E.T
R = np.arange(len(X)); dv = lambda v: v[R, s] - v[R, t]; ds = (1 - S) * dv(v1[m]) + (S - T) * dv(v2[m, s]) + T * dv(v3[m, s, t])
X2, od2, srt2, h2, _ = data(2306, 1_500_000); m2, s2, t2 = od2.T[:3]; S2, T2 = srt2[:, 1], srt2[:, 2]; e2 = val(h2, s2) - val(h2, t2) - (S2 - T2); near = S2 - T2 < .15; key = lambda a, b, d: a * 100 + b * 10 + d; tab = np.zeros((1000, 3)); K = key(m2, s2, t2)
order = np.argsort(K[near]); kk = K[near][order]; AA = np.stack([np.ones(near.sum()), S2[near], S2[near] - T2[near]], 1)[order]; ee = e2[near][order]; cutp = np.flatnonzero(np.diff(kk)) + 1
for idx in np.split(np.arange(len(kk)), cutp):
    if len(idx) > 20:
        tab[kk[idx[0]]] = np.linalg.lstsq(AA[idx], ee[idx], rcond=None)[0]
q = tab[key(m, s, t)]; dt = (S - T) + q[:, 0] + q[:, 1] * S + q[:, 2] * (S - T); lines = [f"{len(X):,} sequences, third named in {bad.mean():.4f};  near ties (S - T < 0.15 M): {c.sum():,}, error sd {e[c].std():.3f} M", "", f"{'prediction from':44s} {'mistakes found':>14s} {'false alarms':>12s} {'variance of the error left':>27s}"]
for nm, d in (("slices: ones and zeros, nothing fitted", ds), ("table per triple of places, linear in S, T", dt)):
    pr = d < 0; lines.append(f"{nm:44s} {np.mean(pr[bad]):14.3f} {np.mean(~bad[pr]):12.3f} {np.mean((real - d)[c] ** 2) / np.mean(e[c] ** 2):27.3f}")
am, as_, at = 9 - m, 9 - s, 9 - t; near5 = S - T < .05; lines += ["", "near ties (S - T < 0.05 M): share wrong, and share of all these mistakes, by which of the two came first and where the maximum lies"]
for nm, k in (("S older, both older than M", (as_ > at) & (at > am)), ("S older, M between", (as_ > am) & (am > at)), ("S older, both younger than M", (am > as_) & (as_ > at)), ("T older, both older than M", (at > as_) & (as_ > am)), ("T older, M between", (at > am) & (am > as_)), ("T older, both younger than M", (am > at) & (at > as_))):
    k = k & near5; lines.append(f"  {nm:32s} {k.sum():7,}  wrong {bad[k].mean():.3f}   share of mistakes {bad[k].sum() / bad[near5].sum():.3f}   mean error of S - T {e[k].mean():+.3f}, sd {e[k].std():.3f}")
txt = "\n".join(lines); print(txt); (HERE / "runner_mistakes_triples.txt").write_text(txt + "\n", encoding="utf-8")
