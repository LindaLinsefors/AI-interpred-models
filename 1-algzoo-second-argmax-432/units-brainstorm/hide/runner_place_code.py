"""Runner, 2026-12-30 (angles). Is the belt of OUR network 'one number per old input', or 'the place of the runner-up' with leftovers nobody needs?

State after t0 = 7 or 8 inputs, S > 0.2 M, both top inputs at least 3 steps old, no pulse in the state.  The remembered values of all other old inputs
(at least 2 steps old) are REPLACED by random ones, uniform between (runner-up - width M) and (runner-up - 0.1 M); the comparators, neuron 2, the runner-up's and the
maximum's own values stay.  A change is kept only if all activities stay >= 0 (up to 80 tries per state).  Then the network runs on with the real inputs.
Share of final answers changed, by size of the change (rms over the replaced places, units of M).
Control: a random change of the eight belt neurons with the same length in the state, also >= 0.
Predictions: place code: under 3% changed at any size.  One number per input that matters: rises with size, above 10% at 0.3 M.
What could go wrong for the place code: the comparators read the belt a little (neuron 8 its sum), so big changes of the sum shift thresholds; hence also an arm
in which the sum of the replaced values is kept.
Output: runner_place_code.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

BELT, K, Us = [0, 3, 10, 11, 12, 13, 14, 15], 61.8, U[::-1]; Gi = np.linalg.inv(Us[2:10][:, BELT]); rng = np.random.default_rng(11); out = []
for t0, N in ((7, 120_000), (8, 120_000)):
    X = sample(N, seed=2300 + t0); h = np.zeros((N, 16))
    for t in range(t0):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    od = np.argsort(-X[:, :t0], 1); R = np.arange(N); M, S = X[R, od[:, 0]], X[R, od[:, 1]]; k = (S > .2 * M) & (np.maximum(od[:, 0], od[:, 1]) <= t0 - 3) & (h[:, [4, 5, 9]].sum(1) == 0)
    X, h, od, M, S = X[k], h[k], od[k], M[k], S[k]; N = len(M); R = np.arange(N); ages = np.arange(2, 10); s = h @ Us[2:10].T                  # scores by age 2..9
    aM, aS = t0 - 1 - od[:, 0], t0 - 1 - od[:, 1]; left = (ages[None] <= t0 - 1) & (ages[None] != aM[:, None]) & (ages[None] != aS[:, None]); rS = s[R, aS - 2]
    y = np.argsort(X, 1)[:, -2]

    def end(h):
        for t in range(t0, 10):
            h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
        return (h @ U.T).argmax(1)
    base = end(h); out += ["", f"state after {t0} inputs, {N:,} states, {left.sum(1).mean():.1f} other old inputs per state; accuracy untouched {np.mean(base == y):.3f}"]
    for width in (.3, .6, 1.0, 1.5):
        for keepsum in (False, True):
            done = np.zeros(N, bool); h2 = h.copy(); size = np.zeros(N); dl = np.zeros(N)
            for _ in range(80):
                i = np.flatnonzero(~done); new = (rS[i] - (.1 + (width - .1) * rng.random((8, len(i)))) * K * M[i]).T; d = np.where(left[i], new - s[i], 0)
                if keepsum:
                    d -= d.sum(1, keepdims=True) / left[i].sum(1, keepdims=True) * left[i]
                g = h[i].copy(); g[:, BELT] += d @ Gi.T; ok = (g[:, BELT] >= 0).all(1) & ((s[i] + d <= (rS[i] - .1 * K * M[i])[:, None]) | ~left[i]).all(1)
                h2[i[ok]] = g[ok]; done[i[ok]] = True; size[i[ok]] = np.sqrt((d[ok] ** 2).sum(1) / left[i][ok].sum(1)) / (K * M[i][ok]); dl[i[ok]] = np.linalg.norm(d[ok] @ Gi.T, axis=1)
            a = end(h2); h3 = h.copy(); dc = np.zeros(N, bool)
            for _ in range(80):
                i = np.flatnonzero(done & ~dc)
                if len(i) == 0:
                    break
                v = rng.standard_normal((len(i), 8)); v *= (dl[i] / np.linalg.norm(v, axis=1))[:, None]; g = h[i].copy(); g[:, BELT] += v; ok = (g[:, BELT] >= 0).all(1); h3[i[ok]] = g[ok]; dc[i[ok]] = True
            b = end(h3); line = f"  down to runner-up - {width:.1f} M{', sum kept' if keepsum else '          '}: done in {done.mean():.2f} of states;  changed by size "
            for lo, hi in ((0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 9)):
                m = done & (size >= lo) & (size < hi); mc = m & dc
                line += f"| {lo:.2f}-{hi:.2f}: {np.mean((a != base)[m]):.3f} (n {m.sum()}; random {np.mean((b != base)[mc]):.3f}) " if m.sum() > 200 else ""
            m = done; out.append(line + f"| accuracy {np.mean((a == y)[m]):.3f} (untouched {np.mean((base == y)[m]):.3f}, random {np.mean((b == y)[m & dc]):.3f})")
txt = "\n".join(out); print(txt); (HERE / "runner_place_code.txt").write_text(txt + "\n", encoding="utf-8")
