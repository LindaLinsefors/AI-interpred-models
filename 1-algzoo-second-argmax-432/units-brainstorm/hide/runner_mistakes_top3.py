"""Runner, 2026-12-30. Are the network's mistakes decided by the few largest inputs?  Take natural sequences, keep the k largest inputs at their places, change all the others, and see whether the same mistake is made.
Changes of the others: set to 0;  drawn anew (normal, below the k-th largest).   Two positive inputs at least (S > 0).
Measured: share of the original mistakes that stay (same wrong input named); share of the changed sequences' own mistakes that were mistakes before; accuracy.
Reference (Juniper): the plain algorithm on noisy values keeps 30 to 36% of the mistakes.
Guesses: with the top three kept and the rest 0, 60 to 75% of the mistakes stay; with the rest drawn anew 45 to 60%; top four about 10 points more.   Output: runner_mistakes_top3.txt"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2302; X = sample(1_000_000, seed=SEED)[:, :10]; rng = np.random.default_rng(SEED + 1)
def run(X):
    h = np.zeros((len(X), 16))
    for t in range(10):
        h = np.maximum(X[:, t:t + 1] * w + h @ W.T, 0)
    return (h @ U.T).argmax(1)
od = np.argsort(-X, 1); X, od = X[(k := np.take_along_axis(X, od, 1)[:, 1] > 0)], od[k]; N = len(X); R = np.arange(N); srt = np.take_along_axis(X, od, 1); p = od[:, 1]; a0 = run(X); bad = a0 != p; rank = np.argsort(od, 1); q = rank[R, a0]
out = [f"{N:,} sequences with S > 0, seed {SEED};  accuracy {1 - bad.mean():.4f};  {bad.sum():,} mistakes:  third {np.mean(q[bad] == 2):.3f}, maximum {np.mean(q[bad] == 0):.3f}, smaller {np.mean(q[bad] > 2):.3f}", "",
       f"{'kept':8s} {'the others':12s} {'accuracy':>8s} | {'mistakes kept, same input':>25s}: {'all':>6s} {'third':>6s} {'max.':>6s} {'smaller':>7s} | {'its own mistakes that were mistakes before':>42s} | {'same answer':>11s}"]
for k in (2, 3, 4, 5, 6):
    for how in ("0", "drawn anew"):
        other = rank >= k; lim = srt[:, k - 1:k]; Y = np.where(other, 0. if how == "0" else norm.ppf(rng.random((N, 10)) * norm.cdf(lim)), X)
        if how == "0":
            Y = np.where(other & (lim < 0), X, Y)
        a = run(Y); b = a != p; same = a == a0; f = lambda m: np.mean(same[bad & m]); out.append(f"top {k:<4d} {how:12s} {1 - b.mean():8.4f} | {'':25s}  {f(q >= 0):6.3f} {f(q == 2):6.3f} {f(q == 0):6.3f} {f(q > 2):7.3f} | {np.mean((bad & same)[b]):42.3f} | {same.mean():11.4f}")
txt = "\n".join(out); print(txt); (HERE / "runner_mistakes_top3.txt").write_text(txt + "\n", encoding="utf-8")
