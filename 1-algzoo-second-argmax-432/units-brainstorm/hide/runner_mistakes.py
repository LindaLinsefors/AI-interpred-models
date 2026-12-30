"""Runner, 2026-12-30. The network's mistakes in the units of the page. At the last step the score of an old input i against the newest place, in input units, is exactly
    g_i = x_i - cut_i + err_i - x_9 + last_i,     cut_i = (x_i - C_i)+ : what the ceiling takes off,     err_i = (C_i - x_i)+ - D_i : error of the deficit,     last_i : everything x_9 does beyond "-x_9" (kinks).
C, D = ceiling and deficit after nine inputs and a 0 (page, section 1).  The network names the largest g_i, or x_9 if all are below 0.
For every mistake (named q instead of p):  g_q - g_p = (x_q - x_p) + (cut_p - cut_q) + (err_q - err_p) + (last_q - last_p).   Then repairs: accuracy if one part were ideal.
Guesses before running: (1) the third is named mostly because of err (deficits), not because the ceiling cuts the runner-up; (2) the maximum is named mostly because of last (the last input releases it);
(3) no ideal part alone repairs more than half of the mistakes.   Output: runner_mistakes.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2301; N = 1_000_000; X = sample(N, seed=SEED)[:, :10]; R = np.arange(N); h = np.zeros((N, 16))
for t in range(9):
    h = np.maximum(X[:, t:t + 1] * w + h @ W.T, 0)
E = (U[:9] - U[9]) / 61.8; COMP = [1, 6, 7, 8]; REST = [n for n in range(16) if n not in COMP]; pre = h @ W.T; z = np.maximum(pre, 0); C = z[:, COMP] @ E[:, COMP].T; D = -(z[:, REST] @ E[:, REST].T); old = X[:, :9]; x9 = X[:, 9:]
g = np.maximum(x9 * w + pre, 0) @ E.T; cut = np.maximum(old - C, 0); err = np.maximum(C - old, 0) - D; last = g - (C - D - x9); assert np.allclose(g, old - cut + err - x9 + last)
full = np.concatenate([g, np.zeros((N, 1))], 1); named = full.argmax(1); od = np.argsort(-X, 1); M, S, T = (X[R, od[:, k]] for k in range(3)); p = od[:, 1]; bad = named != p; ok2 = S > 0; add = lambda a: np.concatenate([a, np.zeros((N, 1))], 1)
rank = np.full((N, 10), 3); [rank.__setitem__((R, od[:, k]), k) for k in range(3)]; rq = rank[R, named]
out = [f"{N:,} sequences, seed {SEED};  accuracy {1 - bad.mean():.4f};  mistakes {bad.sum():,}", f"fewer than two positive inputs: {np.mean(~ok2[bad]):.3f} of the mistakes ({np.mean(~ok2):.4f} of the sequences, {np.mean(bad[~ok2]):.2f} of them wrong)", "", "the other mistakes, by what is named and what the last input is;  means in units of M",
       f"{'named instead':14s} {'last input is':15s} {'share':>6s} | {'lead of right':>13s} {'ceiling cuts right':>18s} {'ceiling cuts named':>18s} {'err right':>9s} {'err named':>9s} {'last right':>10s} {'last named':>10s} | {'S - T':>6s} {'M - S':>6s}"]
b = bad & ok2; role9 = rank[:, 9]; nm = ["the maximum", "the runner-up", "the third", "a smaller one"]
for q in (2, 0, 3):
    for l in range(4):
        k = b & (rq == q) & (role9 == l)
        if k.sum() < .005 * b.sum():
            continue
        i = R[k]; f = lambda a, j: (add(a)[i, j[k]] / M[k]).mean()
        out.append(f"{nm[q]:14s} {nm[l]:15s} {k.sum() / b.sum():6.3f} | {((X[i, p[k]] - X[i, named[k]]) / M[k]).mean():13.3f} {f(cut, p):18.3f} {f(cut, named):18.3f} {f(err, p):9.3f} {f(err, named):9.3f} {f(last, p):10.3f} {f(last, named):10.3f} | {((S - T) / M)[k].mean():6.3f} {((M - S) / M)[k].mean():6.3f}")
txt = "\n".join(out); print(txt); (HERE / f"runner_mistakes_{SEED}.txt").write_text(txt + "\n", encoding="utf-8")
