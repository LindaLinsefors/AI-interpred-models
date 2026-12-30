"""Runner, 2026-12-30 (angles). Third version of 'only the sum of the leftovers matters', without the two flaws of the earlier ones (empty places flattened; few
leftovers at small t).

(1) one edit after step 7 or 8 (5 to 7 existing old places, minus the top two): leftovers -> mean | -> permuted | -> constant + one 43 deg wave (3 numbers) | control: a
    permutation in which the runner-up's place takes part.  Share of final answers changed, quiet states and states within one step of an event.
(2) the edit after EVERY step 4..8, existing leftovers only: accuracy.   (a) always, (b) only in states without a pulse and with both top inputs at least 2 steps old.
Runner-up = the old input the network itself has on top ('own'), so no knowledge of the task enters except the maximum's place.
Guesses: (1) mean 5% quiet, 15% near an event; permuted a little more; wave 3%.  (2) mean always 0.88, only quiet 0.94, wave always 0.93.
Output: runner_flatten3.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

BELT, K, Us = [0, 3, 10, 11, 12, 13, 14, 15], 61.8, U[::-1]; Gi = np.linalg.inv(Us[2:10][:, BELT]); N = 100_000; X = sample(N, seed=2600); y = np.argsort(X, 1)[:, -2]; R = np.arange(N); ages = np.arange(2, 10)
WAVE = np.stack([np.ones(8), np.cos(np.radians(42.75) * ages), np.sin(np.radians(42.75) * ages)], 1)


def edit(h, t, form, rng, quiet_only=False):
    od = np.argsort(-X[:, :t + 1], 1); aM, aS = t - od[:, 0], t - od[:, 1]; s = h @ Us[2:10].T; z = np.where((ages[None] <= t) & (ages[None] != aM[:, None]), s, -np.inf); own = ages[z.argmax(1)]
    lf = (ages[None] <= t) & (ages[None] != aM[:, None]) & (ages[None] != own[:, None]); n = np.maximum(lf.sum(1, keepdims=True), 1)
    if form == "mean":
        new = np.where(lf, (s * lf).sum(1, keepdims=True) / n, s)
    elif form == "wave":
        A = np.einsum("ni,ij,ik->njk", lf.astype(float), WAVE, WAVE) + 1e-6 * np.eye(3); c = np.linalg.solve(A, np.einsum("ni,ij,ni->nj", lf.astype(float), WAVE, s)[..., None])[..., 0]; new = np.where(lf, c @ WAVE.T, s)
    else:                                                                # permuted; 'with top': the network's runner-up takes part
        g = lf | (ages[None] == own[:, None]) if form == "with top" else lf; o1, o2 = np.argsort(np.where(g, rng.random((N, 8)), 9), 1), np.argsort(np.where(g, np.arange(8)[None], 9), 1); new = s.copy()
        np.put_along_axis(new, o2, np.where(np.take_along_axis(g, o2, 1), np.take_along_axis(s, o1, 1), np.take_along_axis(s, o2, 1)), 1)
    quiet = (aM >= 2) & (aS >= 2) & (h[:, [4, 5, 9]].sum(1) == 0); g = h.copy(); g[:, BELT] += (new - s) @ Gi.T; g = np.maximum(g, 0); size = np.sqrt((((new - s) * lf) ** 2).sum(1) / n[:, 0]) / K
    return (np.where(quiet[:, None], g, h) if quiet_only else g), quiet, size


def run(form=None, quiet_only=False, single=None):
    rng = np.random.default_rng(1); h = np.zeros((N, 16)); info = None
    for t in range(10):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
        if form and (t == single if single is not None else 4 <= t <= 8):
            h, q, s = edit(h, t, form, rng, quiet_only); info = (q, s)
    return (h @ U.T).argmax(1), info


base, _ = run(); Mx = np.sort(X[:, :8], 1); ok = Mx[:, -2] > .2 * Mx[:, -1]; out = [f"{N:,} sequences; network {np.mean(base == y):.3f}", "(1) one edit; share of final answers changed (rms size of the edit / M; accuracy)"]
for t in (7, 8):
    for form in ("mean", "permuted", "wave", "with top"):
        a, (q, sz) = run(form, single=t); f = lambda k: f"{np.mean((a != base)[k]):.3f} ({np.sqrt(np.mean((sz[k] / Mx[k, -1]) ** 2)):.3f}; {np.mean((a == y)[k]):.3f}, network {np.mean((base == y)[k]):.3f})"
        out.append(f"    after step {t}, {form:9s} quiet: {f(q & ok)}    near an event: {f(~q & ok)}")
out.append("(2) after every step 4..8: accuracy | same answer as the network")
for form, qo in (("mean", False), ("mean", True), ("permuted", False), ("permuted", True), ("wave", False), ("wave", True), ("with top", True)):
    a, _ = run(form, qo); out.append(f"    {form:9s} {'only quiet states' if qo else 'always           '}  {np.mean(a == y):.3f} | {np.mean(a == base):.3f}")
txt = "\n".join(out); print(txt); (HERE / "runner_flatten3.txt").write_text(txt + "\n", encoding="utf-8")
