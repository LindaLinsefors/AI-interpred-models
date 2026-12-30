"""Runner, 2026-12-30 (units brainstorm, round 3). Is the part below the floor really free to float, in the STATE?

runner_sixteen.py (3): random pushes on the remembered values of inputs below the floor (kept 0.15 M below the runner-up)
changed 13% of the answers three steps later, but half of the states were clipped.  Here: unclipped states only, answer read
at once and 1, 2, 3 steps later, against the same-size push on ALL old inputs but the top two not excluded (control), and
where the changed answers go.  Also: does a pushed value stay where it is put (carry)?
Output: runner_floating.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

C = [1, 6, 7, 8]; Us = U[::-1]; K = 61.8; t0 = 7; N = 120_000
lam, V = np.linalg.eig(W[np.ix_(C, C)]); L = np.linalg.inv(V); i = np.argsort(-abs(lam))
T = np.zeros((16, 16)); T[0, 2] = 1; T[1, C], T[2, C] = L[i[0]].real, L[i[0]].imag; T[3, C], T[4, C] = L[i[2]].real, L[i[2]].imag
T[5:13] = Us[2:10]; T[13, 4] = T[14, 5] = T[15, 9] = 1; Ti = np.linalg.inv(T)
X = sample(N, seed=1341); R = np.arange(N)
h = np.zeros((N, 16))
for t in range(t0):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
od = np.argsort(-X[:, :t0], 1); M, S = X[R, od[:, 0]], X[R, od[:, 1]]
keep = (S > 0.2 * M) & (od[:, 0] <= t0 - 3) & (od[:, 1] <= t0 - 3)
P = np.arange(t0 - 2); col = 5 + (t0 - 1 - P) - 2                         # columns of the scores of inputs 0..4
r = h @ T.T[:, col]; rS = r[R, np.minimum(od[:, 1], t0 - 3)]
low = X[:, :t0 - 2] < 0.75 * S[:, None]
rng = np.random.default_rng(0)


def path(h):
    A = [(h @ U.T)[:, 9 - (t0 - 1):].argmax(1)]; H = [h]
    for t in range(t0, 10):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0); H.append(h); A.append((h @ U.T)[:, 9 - t:].argmax(1))
    return A, H


A0, H0 = path(h)
out = [f"state after {t0} inputs; pushes on remembered values, unclipped states only; share of answers changed at once, 1, 2, 3 steps later", ""]
for lab, grp in (("below the floor only", low), ("control: all old inputs, top two included", np.ones_like(low))):
    for size in (0.03, 0.06, 0.12):
        d = rng.normal(size=(N, t0 - 2)) * size * K * M[:, None] * grp
        cnt = np.maximum(grp.sum(1, keepdims=True), 1); d -= d.sum(1, keepdims=True) / cnt * grp
        ok = keep & (grp.sum(1) >= 2)
        if grp is low:
            ok &= ((r + d <= (rS - 0.15 * K * M)[:, None]) | ~grp).all(1)
        dz = np.zeros((N, 16)); dz[:, col] = d
        h2 = h + dz @ Ti.T; ok &= (h2 > -1e-9).all(1)
        A, H = path(np.maximum(h2, 0))
        ch = [np.mean((a != b)[ok]) for a, b in zip(A, A0)]
        c3 = ok & (A[3] != A0[3]); y3 = np.argsort(X, 1)[:, -2]
        push = np.sqrt((d ** 2).sum(1) / cnt[:, 0])[ok] / (K * M[ok])
        # carry: score difference of the pushed input to the runner-up, after 1 and 2 steps, regressed on the push
        s = []
        for k in (1, 2):
            D = (H[k] - H0[k]) @ Us.T; dd = np.stack([D[:, t0 - 1 - p + k] - D[R, t0 - 1 - od[:, 1] + k] for p in P], 1)
            s.append((dd[ok] * d[ok] * grp[ok]).sum() / (d[ok] ** 2).sum())
        out.append(f"   {lab:42s} rms {np.sqrt(np.mean(push ** 2)):.3f} M, n = {ok.sum():6,}:  " + "  ".join(f"{c:.3f}" for c in ch)
                   + f"    kept after 1, 2 steps: {s[0]:.2f}, {s[1]:.2f}    accuracy at the end {np.mean((A[3] == y3)[ok]):.3f} (untouched {np.mean((A0[3] == y3)[ok]):.3f})")
txt = "\n".join(out); print(txt); (HERE / "runner_floating.txt").write_text(txt + "\n", encoding="utf-8")
