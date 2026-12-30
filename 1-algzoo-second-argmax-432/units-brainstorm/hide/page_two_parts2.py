"""Runner, 2026-12-30. Follow-up to page_two_parts.py: what is the common error e_i = ceiling_i - L_i = deficit_i - (L_i - x_i)+ at the places other than the maximum's?
Claim: four neurons can only draw a smooth curve over the places, so the ceiling is low around the maximum's place too:  e_i = (M - S) g(a_i, a_M), g smooth, minimum next to the maximum.
(1) share of the variance of c_i - M left by (M - S) x table(a_i, a_M), fitted on one half of the states, tested on the other;  (2) g by distance;  (3) after a new maximum the comparators are
off: how much do the remembered values of the other old inputs move, and is it minus this error?    (4) other networks: comparators' share (names old maximum without them) from o2.
Output: page_two_parts2.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N, n = 200_000, 7; X = sample(N, seed=2111)[:, :n]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); h = np.zeros((N, 16))
for t in range(n):
    h = step(h, X[:, t])
od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; k = (S > .2) & (np.maximum(m, s) <= n - 3) & (h[:, [4, 5, 9]].sum(1) < 1e-9); C = [1, 6, 7, 8]; O = [q for q in range(16) if q not in C]; zero = np.zeros(N)
D = (U[9 - n:9] - U[9]) / 61.8; g = step(h, zero); ceil, defi = g[:, C] @ D[:, C].T, -(g[:, O] @ D[:, O].T); r0 = ceil - defi; lead = (1 - S)[:, None]; age = n - np.arange(n)[None].repeat(N, 0); aM = (n - m)[:, None].repeat(n, 1)
ok = k[:, None] & (np.arange(n)[None] != m[:, None]) & (age >= 3); e = ceil - 1; half = (R % 2 == 0)[:, None]; T = np.zeros((12, 12)); out = []
for a in range(3, n + 1):
    for b in range(3, n + 1):
        i = ok & half & (age == a) & (aM == b)
        if i.sum() > 50:
            l = lead.repeat(n, 1)[i]; T[a, b] = (e[i] * l).sum() / (l ** 2).sum()
te = ok & ~half; p = (T[age, aM] * lead)[te]; out.append(f"(1) ceiling - M at places other than the maximum's: sd {e[te].std():.3f};  left by (M - S) x table(age, maximum's age): {np.var(e[te] - p) / np.mean(e[te] ** 2):.3f} of its mean square")
out.append("(2) (ceiling - M) / (M - S) by age of the place (rows) and age of the maximum (columns), ages when read; the maximum's own column entry is the ceiling there: S = -1"); out.append("          " + "".join(f"{b:8d}" for b in range(3, n + 1)))
for a in range(3, n + 1):
    row = []
    for b in range(3, n + 1):
        if a == b:
            i = k & (n - m == b); row.append(f"[{((ceil[R, m] - 1)[i] * (1 - S)[i]).sum() / ((1 - S)[i] ** 2).sum():+.2f}]")
        else:
            row.append(f"{T[a, b]:+.2f}")
    out.append(f"    {a:4d}  " + "".join(f"{v:>8s}" for v in row))
x = 1.1 + .9 * np.random.default_rng(2).random(N); g1 = step(step(h, x), zero); r1 = (g1 @ (U[8 - n:8] - U[9]).T) / 61.8; d = (r1 - r0)[te]; q = -e[te]; c = np.polyfit(q, d, 1); out.append(f"(3) change of the remembered value at a new maximum, places other than the old maximum's: sd {d.std():.3f};  against -(ceiling - M): correlation {np.corrcoef(q, d)[0, 1]:.3f}, slope {c[0]:.2f}, offset {c[1]:+.2f}")
i = k; out.append(f"    old maximum: change {np.mean((r1 - r0)[R, m][i]):+.3f}, M - r before {np.mean((1 - r0[R, m])[i]):+.3f};  comparators all off {np.mean((step(h, x)[:, C][i] < 1e-9).all(1)):.3f}")
txt = "\n".join(out); print(txt); (HERE / "page_two_parts2.txt").write_text(txt + "\n", encoding="utf-8")
