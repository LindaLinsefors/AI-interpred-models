"""Runner, 2026-12-30. Juniper's exact cut of a remembered value (juniper_48): r_i = ceiling_i - deficit_i, ceiling = what the comparators 1, 6, 7, 8 give to place i, deficit = what the other neurons take off
(both against the newest place, after one more input 0, divided by 61.8).   Recomputed, and compared with an idea of mine:
    an old input counts as min(x_i, L_i), L_i = the largest of the OTHER inputs,  and  min(x, L) = L - (L - x)+ :   ceiling_i = L_i (M everywhere, S at the maximum),  deficit_i = (L_i - x_i)+ (0 at the maximum).
Guess: right on average (means within 0.1 M by role), but with a spread of 0.2 to 0.4 M in each part that cancels in the difference.
Also: a next input above all thresholds silences the comparators; is then the smallest deficit named?       Output: page_two_parts.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N, n = 150_000, 8; X = sample(N, seed=2101)[:, :n]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); h = np.zeros((N, 16))
for t in range(n):
    h = step(h, X[:, t])
od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; k = (S > .2) & (np.maximum(m, s) <= n - 3) & (h[:, [4, 5, 9]].sum(1) < 1e-9); g = step(h, np.zeros(N)); C = [1, 6, 7, 8]; O = [q for q in range(16) if q not in C]
D = (U[9 - n:9] - U[9]) / 61.8; ceil, defi = g[:, C] @ D[:, C].T, -(g[:, O] @ D[:, O].T); L = np.where(np.arange(n)[None] == m[:, None], S[:, None], 1.); idd = np.maximum(L - np.maximum(X, .75 * S[:, None]), 0); role = np.full((N, n), 2); role[R, m] = 0; role[R, s] = 1; age = n - np.arange(n)[None].repeat(N, 0)                 # age when read
f = lambda v: f"{v.mean():+.2f} (sd {v.std():.2f})"; out = [f"{k.sum():,} calm states after {n} inputs, S > 0.2 M; units of M;  mean (sd);  mean S = {S[k].mean():.2f}", f"{'place of':18s} ceiling           L (idea)          ceiling - L        deficit           idea (L - x)+     deficit - idea     r = ceiling - deficit   r - min(x, L)"]
for nm, q in (("maximum", 0), ("runner-up", 1), ("other, old >= 3", 2)):
    a = k[:, None] & (role == q) & (age >= 3); out.append(f"{nm:18s} {f(ceil[a]):17s} {f(L[a]):17s} {f((ceil - L)[a]):18s} {f(defi[a]):17s} {f(idd[a]):17s} {f((defi - idd)[a]):18s} {f((ceil - defi)[a]):22s}  {f((ceil - defi - np.minimum(np.maximum(X, .75 * S[:, None]), L))[a])}")
out += ["", "by age when read: maximum's ceiling - S, maximum's deficit;  runner-up's ceiling - M, runner-up's deficit - (M - S)"]
for a in range(3, 9):
    i, j = k & (n - m == a), k & (n - s == a); out.append(f"    age {a}:   {f(ceil[R, m][i] - S[i])}   {f(defi[R, m][i])}   |   {f(ceil[R, s][j] - 1)}   {f(defi[R, s][j] - (1 - S[j]))}")
v = np.maximum(h @ W.T + 1.5 * w, 0) @ U.T; named = v.argmax(1) - (9 - n); dd = defi.copy(); dd[:, -1] = 9; out.append(f"\nnext input 1.5 M: the network names the old maximum in {np.mean((named == m)[k]):.3f};  the place with the smallest deficit is the one it names in {np.mean((dd[:, :-1].argmin(1) == named)[k]):.3f}, and is the maximum in {np.mean((dd[:, :-1].argmin(1) == m)[k]):.3f}")
txt = "\n".join(out); print(txt); (HERE / "page_two_parts.txt").write_text(txt + "\n", encoding="utf-8")
