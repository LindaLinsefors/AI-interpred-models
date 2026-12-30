"""Runner, 2026-12-30 (units brainstorm, round 5). Is the maximum remembered as 'a bit below the runner-up' (S - 0.11 M) or simply as
'the floor' (F), like every input that is too low?  If the second, equation (1) of units.md becomes
    r = max(x, F),  except that the maximum counts as F too,
and what is hidden is M - F, not M - S + 0.11 M.  (Kestrel: the clock's radius follows M - F; Juniper B1: pooled, S + c leaves 0.103 of the
variance of r / M, F + c 0.130.)

States after 5..8 inputs, S > 0.2 M, maximum and runner-up both at least 2 steps old. r = remembered value of the maximum (linear reading, as in
runner_steps.py). F = neuron 5's level, by bisection.
(1) per cell (which of the two came first, distance e in steps): medians [10%, 90%] of (r - S) / M and (r - F) / M, and of (S - F) / M.
(2) variance of r / M left by each law: one constant | one constant per cell.
(3) the same for all other old inputs that were below the floor when they arrived (do they and the maximum sit at the same height?).
Guess: where the runner-up came 5-7 steps after the maximum, r - F stays within 0.05 of its overall median while r - S drops by 0.1 or more;
in the other cells both laws do equally well.
Output: runner_max_is_floor.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us, K, N = U[::-1], 61.8, 60_000
step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)


def floor(h, M):
    lo, hi = -3 * M, -(h @ W[4]) / w[4] - 1e-9
    for _ in range(26):
        mid = (lo + hi) / 2; up = step(h, mid) @ W[5] > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


rows, low = [], []
for t in (5, 6, 7, 8):
    X = sample(N, seed=1700 + t)[:, :t]; h = np.zeros((N, 16)); Fa = np.full((N, t), np.nan)
    for s in range(t):
        if s >= 2:
            q = np.sort(X[:, :s], 1); ok = q[:, -2] > 0; Fa[ok, s] = floor(h[ok], q[ok, -1])       # floor when x_s arrived
        h = step(h, X[:, s])
    od = np.argsort(-X, 1); R = np.arange(N); iM, iS = od[:, 0], od[:, 1]; M, S = X[R, iM], X[R, iS]
    k = (S > .2 * M) & (np.maximum(iM, iS) <= t - 2)
    s0 = step(h, np.zeros(N)) @ Us.T; r = (s0[:, [t - p for p in range(t)]] - s0[:, [0]]) / K; F = floor(h, np.maximum(M, 1e-3))
    rows.append(np.c_[r[R, iM], S, F, M, iS - iM, t - iM][k])
    under = (X < Fa) & (np.arange(t)[None] <= t - 2) & k[:, None]
    ii, jj = np.nonzero(under); low.append(np.c_[r[ii, jj], S[ii], F[ii], M[ii], (iS - iM)[ii]])
D, L = np.concatenate(rows), np.concatenate(low)
q3 = lambda v: f"{np.median(v):+.3f} [{np.quantile(v, .1):+.3f}, {np.quantile(v, .9):+.3f}]"


def table(D, name):
    r, S, F, M, d = D[:, :5].T; y, s, f = r / M, S / M, F / M
    out = ["", f"{name}: n = {len(D):,}", "    cell                                  n     (r - S) / M                 (r - F) / M                 (S - F) / M"]
    cells = [("maximum first, runner-up e later", 1), ("runner-up first, maximum e later", -1)]
    for lab, sg in cells:
        for e in range(1, 7):
            k = d == sg * e
            if k.sum() > 300:
                out.append(f"    {lab}, e = {e}   {k.sum():6d}   {q3((y - s)[k])}   {q3((y - f)[k])}   {q3((s - f)[k])}")
    out.append(f"    all{'':36s}{len(D):6d}   {q3(y - s)}   {q3(y - f)}   {q3(s - f)}")

    def left(z):                                                        # variance left: one constant | one per cell
        per = z.copy()
        for c in np.unique(d):
            per[d == c] -= z[d == c].mean()
        return f"{np.var(z) / np.var(y):.3f} | {np.var(per) / np.var(y):.3f}"
    A = np.c_[np.ones(len(y)), s, f]; co = np.linalg.lstsq(A, y, rcond=None)[0]
    out.append(f"    variance of r / M left (one constant | one per cell):  S + c: {left(y - s)};   F + c: {left(y - f)};   mean of both + c: {left(y - (s + f) / 2)};   free fit {co[0]:+.2f} + {co[1]:+.2f} S + {co[2]:+.2f} F: {np.var(y - A @ co) / np.var(y):.3f}")
    return out


out = ["r = remembered value; states after 5..8 inputs, S > 0.2 M, both top inputs at least 2 steps old"] + table(D, "THE MAXIMUM") + table(L, "OTHER INPUTS THAT WERE BELOW THE FLOOR WHEN THEY ARRIVED")
txt = "\n".join(out); print(txt); (HERE / "runner_max_is_floor.txt").write_text(txt + "\n", encoding="utf-8")
