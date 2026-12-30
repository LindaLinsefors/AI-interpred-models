"""Runner, 2026-12-30. Continues runner_mistakes.py (same split g_i = x_i - cut_i + err_i - x_9 + last_i), for sequences whose last input is smaller than the top three (half of all mistakes, 0.70 of the sequences).
Which part has to be ideal for the mistakes to go away?   (a) no error of the deficits at the top three (err = 0);  (b) the ceiling cuts only the maximum (cut = 0 for all other places);  (c) both;
(d) the maximum is always hidden enough (its g at most the runner-up's - 0.05 M).   Mistakes repaired, new mistakes made, accuracy.
Guess (from runner_mistakes.py): (a) repairs most, (b) almost nothing.   Output: runner_mistakes_repair.txt"""
import sys

import numpy as np

from runner_mist_common import E, HERE, W, sample, w

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2311; N = 1_000_000; X = sample(N, seed=SEED)[:, :10]; h = np.zeros((N, 16))
for t in range(9):
    h = np.maximum(X[:, t:t + 1] * w + h @ W.T, 0)
C4 = [1, 6, 7, 8]; REST = [n for n in range(16) if n not in C4]; pre = h @ W.T; z = np.maximum(pre, 0); C = z[:, C4] @ E[:, C4].T; D = -(z[:, REST] @ E[:, REST].T); old, x9 = X[:, :9], X[:, 9:]; g = np.maximum(x9 * w + pre, 0) @ E.T
cut = np.maximum(old - C, 0); err = np.maximum(C - old, 0) - D; od = np.argsort(-X, 1); srt = np.take_along_axis(X, od, 1); R = np.arange(N); rank = np.argsort(od, 1); k = (srt[:, 1] > 0) & (rank[:, 9] > 2); m, s = od[:, 0], od[:, 1]
name = lambda g: np.concatenate([g, np.zeros((N, 1))], 1).argmax(1); bad = name(g) != s; top3 = rank[:, :9] < 3; ismax = rank[:, :9] == 0; hid = g.copy(); i = np.flatnonzero(k); hid[i, m[i]] = np.minimum(g[i, m[i]], g[i, s[i]] - .05 * srt[i, 0])
out = [f"{k.sum():,} sequences, last input smaller than the top three, S > 0;  accuracy {1 - bad[k].mean():.4f}", "", f"{'made ideal':44s} {'mistakes repaired':>17s} {'new mistakes (share of old)':>28s} {'accuracy':>9s}"]
for nm, v in (("(a) deficits of the top three without error", g - err * top3), ("    of the runner-up and third only", g - err * (top3 & ~ismax)), ("(b) ceiling cuts nothing but the maximum", g + cut * ~ismax), ("(c) both", g - err * top3 + cut * ~ismax), ("(d) maximum always hidden by 0.05 M or more", hid)):
    b = name(v) != s; out.append(f"{nm:44s} {np.mean(~b[k & bad]):17.3f} {np.sum(b[k & ~bad]) / np.sum(bad[k]):28.3f} {1 - b[k].mean():9.4f}")
e = (err / srt[:, :1])[R[k], s[k]]; c = (cut / srt[:, :1])[R[k], s[k]]; q = lambda v: ", ".join(f"{x:+.3f}" for x in np.quantile(v, (.05, .25, .5, .75, .95))); out += ["", f"runner-up's deficit error, quantiles 5/25/50/75/95% (M): {q(e)}", f"what the ceiling cuts off the runner-up (M):              {q(c)};  cut at all in {np.mean(c > 1e-9):.2f}"]
txt = "\n".join(out); print(txt); (HERE / f"runner_mistakes_repair{'' if SEED == 2311 else '_' + str(SEED)}.txt").write_text(txt + "\n", encoding="utf-8")
