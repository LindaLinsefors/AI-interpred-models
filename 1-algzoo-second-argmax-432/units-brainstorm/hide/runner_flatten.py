"""Runner, 2026-12-30 (angles). Can the whole belt be reduced, AT EVERY STEP, to: the runner-up's mark, the maximum's mark, and one common value for all the rest?

After every step t = 3..8 the scores of the eight places (ages 2..9; places before the first input included) are rewritten by changing the eight belt neurons
only: places that are neither the maximum's nor the runner-up's ('leftovers') all get the same value.  Then the network reads the next input.  Final answer from
the untouched last state.  100,000 sequences.
Arms:  mean        common value = mean of the leftovers (their sum is kept)
       shuffle     leftovers permuted at random among their places (sum kept, values kept, places lost)
       low         common value = runner-up - 0.2 M (sum not kept): control
       top swapped the same as 'mean', but with one leftover place exempted at random instead of the runner-up's: control (is the runner-up's mark needed?)
       no max      as 'mean', the maximum's mark flattened too
 'who is the runner-up' : task = the true one;  own = the old input that the network itself puts on top (so the edit can't correct its mistakes).
 Negative activities after the edit are set to 0 (share printed) or left negative.
Guesses: mean 0.93, shuffle 0.90, low below 0.6, top swapped below 0.6, no max below 0.7.
Output: runner_flatten.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

BELT, K, Us = [0, 3, 10, 11, 12, 13, 14, 15], 61.8, U[::-1]; Gi = np.linalg.inv(Us[2:10][:, BELT]); N = 100_000; X = sample(N, seed=2400); y = np.argsort(X, 1)[:, -2]; R = np.arange(N); ages = np.arange(2, 10); neg = []


def run(arm=None, who="own", clip=True, seed=0):
    rng = np.random.default_rng(seed); h = np.zeros((N, 16)); bad = []
    for t in range(10):
        h = np.maximum(X[:, t, None] * w + np.maximum(h, 0) @ W.T if clip else X[:, t, None] * w + h @ W.T, 0)
        if arm is None or t < 3 or t == 9:
            continue
        od = np.argsort(-X[:, :t + 1], 1); aM, aS = t - od[:, 0], t - od[:, 1]; s = h @ Us[2:10].T; M = np.maximum(X[R, od[:, 0]], 0)
        if who == "own":                                                 # best old place by the network's own scores, the maximum's place excluded
            z = np.where((ages[None] <= t) & (ages[None] != aM[:, None]), s, -np.inf); aS = ages[z.argmax(1)]
        keepM, keepS = ages[None] == aM[:, None], ages[None] == aS[:, None]
        if arm == "top swapped":
            z = np.where((ages[None] <= t) & ~keepM & ~keepS, rng.random((N, 8)), -1); keepS = ages[None] == ages[z.argmax(1)][:, None]
        if arm == "no max":
            keepM = np.zeros_like(keepM)
        lf = ~(keepM | keepS); m = (s * lf).sum(1, keepdims=True) / lf.sum(1, keepdims=True)
        if arm == "shuffle":
            o1 = np.argsort(np.where(lf, rng.random((N, 8)), 9), 1); o2 = np.argsort(np.where(lf, np.arange(8)[None], 9), 1); new = s.copy(); src = np.take_along_axis(s, o1, 1); put = np.take_along_axis(lf, o2, 1)
            np.put_along_axis(new, o2, np.where(put, src, np.take_along_axis(s, o2, 1)), 1)
        elif arm == "low":
            top = np.where(aS >= 2, s[R, np.clip(aS - 2, 0, 7)], s.max(1)); new = np.where(lf, (top - .2 * K * M)[:, None], s)
        else:
            new = np.where(lf, m, s)
        h = h.copy(); h[:, BELT] += (new - s) @ Gi.T; bad.append(np.mean((h[:, BELT] < -1e-9).any(1)))
    neg.append(np.mean(bad) if bad else 0); return ((np.maximum(h, 0)) @ U.T).argmax(1)


base = run(); ok = np.sort(X, 1)[:, -2] > .2 * X.max(1); out = [f"{N:,} sequences; network {np.mean(base == y):.3f} (S > 0.2 M: {np.mean((base == y)[ok]):.3f})", "arm             runner-up  negatives   accuracy  | S > 0.2 M | same answer as the network | share of edits with a negative activity"]
for arm, who, clip in (("mean", "own", True), ("mean", "own", False), ("mean", "task", True), ("shuffle", "own", True), ("shuffle", "own", False), ("low", "own", True), ("top swapped", "own", True), ("no max", "own", True)):
    a = run(arm, who, clip); out.append(f"{arm:14s}  {who:6s}     {'set to 0' if clip else 'left    '}    {np.mean(a == y):.3f}   |   {np.mean((a == y)[ok]):.3f}   |  {np.mean(a == base):.3f}   |  {neg[-1]:.2f}")
txt = "\n".join(out); print(txt); (HERE / "runner_flatten.txt").write_text(txt + "\n", encoding="utf-8")
