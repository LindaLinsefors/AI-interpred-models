"""Runner, 2026-12-30 (angles). Where does 'flatten the leftovers to their mean' (runner_flatten.py) break the network?  One edit at one step t, then the real network.
Situations after step t: age of the maximum aM and of the runner-up aS; 'pulse' = neuron 4, 5 or 9 active in the state.
Places flattened: all (also places before the first input) | only inputs that exist.   Share of final answers changed (accuracy of the network in brackets).
Also: what part of a leftover's value matters: replace leftovers by  mean + alpha (value - mean), alpha = 0, 0.5, and by a straight line / one cosine over the
places fitted to them (does a smooth profile do?).
Guess: quiet states 3% (as in runner_place_code), states with a pulse on its way 15% or more; including the empty places makes it worse.
Output: runner_flatten2.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

BELT, K, Us = [0, 3, 10, 11, 12, 13, 14, 15], 61.8, U[::-1]; Gi = np.linalg.inv(Us[2:10][:, BELT]); N = 60_000; X = sample(N, seed=2500); y = np.argsort(X, 1)[:, -2]; R = np.arange(N); ages = np.arange(2, 10)
H = [np.zeros((N, 16))]
for t in range(10):
    H.append(np.maximum(X[:, t, None] * w + H[-1] @ W.T, 0))


def end(h, t):
    for s in range(t + 1, 10):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    return (h @ U.T).argmax(1)


base = end(H[10], 9); res = {}
sits = ("quiet, no pulse", "quiet, a pulse of 5", "aM = 0", "aM = 1", "aM >= 2, aS = 0", "aM >= 2, aS = 1"); forms = ("all, mean", "existing, mean", "existing, half", "existing, line", "existing, wave", "existing, low")
for t in (4, 5, 6, 7, 8):
    h = H[t + 1]; od = np.argsort(-X[:, :t + 1], 1); M, S = X[R, od[:, 0]], X[R, od[:, 1]]; aM, aS = t - od[:, 0], t - od[:, 1]; s = h @ Us[2:10].T; good = S > .2 * M
    sit = {"quiet, no pulse": (aM >= 2) & (aS >= 2) & (h[:, [4, 5, 9]].sum(1) == 0), "quiet, a pulse of 5": (aM >= 2) & (aS >= 2) & (h[:, 5] > 0), "aM = 0": aM == 0, "aM = 1": aM == 1, "aM >= 2, aS = 0": (aM >= 2) & (aS == 0), "aM >= 2, aS = 1": (aM >= 2) & (aS == 1)}
    for f in forms:
        lf = (ages[None] != aM[:, None]) & (ages[None] != aS[:, None]) & ((ages[None] <= t) | f.startswith("all")); n = np.maximum(lf.sum(1, keepdims=True), 1); m = (s * lf).sum(1, keepdims=True) / n
        if f.endswith("mean"):
            new = np.where(lf, m, s)
        elif f.endswith("half"):
            new = np.where(lf, (m + s) / 2, s)
        elif f.endswith("low"):
            new = np.where(lf, m - .1 * K * np.maximum(M, 0)[:, None], s)
        else:                                                            # least squares per state on the leftovers: 1 + line, or 1 + cos + sin
            B = np.stack([np.ones(8), ages - 5.5] if f.endswith("line") else [np.ones(8), np.cos(np.radians(42.75) * ages), np.sin(np.radians(42.75) * ages)], 1); A = np.einsum("ni,ij,ik->njk", lf.astype(float), B, B) + 1e-6 * np.eye(B.shape[1]); c = np.linalg.solve(A, np.einsum("ni,ij,ni->nj", lf.astype(float), B, s)[..., None])[..., 0]; new = np.where(lf, c @ B.T, s)
        g = h.copy(); g[:, BELT] += (new - s) @ Gi.T; a = end(np.maximum(g, 0), t)
        for nm, k in sit.items():
            k = k & good; res.setdefault((nm, f), []).append((np.sum((a != base)[k]), k.sum(), np.sum((base == y)[k]), np.sum((a == y)[k]), np.sum((g[k] < -1e-9).any(1)), (np.abs(new - s)[k] ** 2).sum() / (K ** 2 * (M[k] ** 2)[:, None] * lf[k]).sum() * k.sum()))
out = [f"one edit at step t = 4..8, {N:,} sequences, S > 0.2 M; share of final answers changed (accuracy after the edit; share with a negative activity set to 0)", f"{'after step t':22s} {'n':>8s}  network   " + "  ".join(f"{f:^22s}" for f in forms)]
for nm in sits:
    v = {f: np.sum(res[nm, f], 0) for f in forms}; z = v[forms[0]]; out.append(f"{nm:22s} {int(z[1]):8,d}   {z[2] / z[1]:.3f}    " + "  ".join(f"{v[f][0] / v[f][1]:.3f} ({v[f][3] / v[f][1]:.3f}; {v[f][4] / v[f][1]:.2f})   " for f in forms))
txt = "\n".join(out); print(txt); (HERE / "runner_flatten2.txt").write_text(txt + "\n", encoding="utf-8")
