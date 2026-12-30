"""Runner, 2026-12-30. Is the smooth curve of page_two_parts2.py the clock's cosine?   ceiling_i - M = (M - S) [alpha + beta cos(42.75 deg (a_i - a_M))], fitted on half the states, tested on the rest,
at the places of old inputs (3 or more steps old when read), the maximum's own place included; after 6, 7, 8 and 9 - 1 inputs.  Rivals: table(a_i, a_M); a dip at the maximum's place only.
Output: page_two_parts3.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

X0 = sample(120_000, seed=2121); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); C = [1, 6, 7, 8]; A, B, E, LD, RL, ST, DF, XX = [], [], [], [], [], [], [], []
for n in (6, 7, 8):
    X = X0[:, :n]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); h = np.zeros((N, 16))
    for t in range(n):
        h = step(h, X[:, t])
    od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; k = (S > .2) & (np.maximum(m, s) <= n - 3) & (h[:, [4, 5, 9]].sum(1) < 1e-9); g = step(h, np.zeros(N)); D = (U[9 - n:9] - U[9]) / 61.8; O = [q for q in range(16) if q not in C]; c, d = g[:, C] @ D[:, C].T, -(g[:, O] @ D[:, O].T)
    for p in range(n - 2):
        A.append((n - p) * np.ones(k.sum())); B.append((n - m)[k]); E.append((c[:, p] - 1)[k]); DF.append(d[k, p]); LD.append((1 - S)[k]); RL.append(np.where(m == p, 0, np.where(s == p, 1, 2))[k]); ST.append(R[k]); XX.append(np.maximum(X[:, p], .75 * S)[k])
A, B, E, LD, RL, ST, DF, XX = map(np.concatenate, (A, B, E, LD, RL, ST, DF, XX)); half = ST % 2 == 0; cos = np.cos(np.radians(42.75) * (A - B)); out = [f"{len(E):,} places of old inputs; mean square of (ceiling - M): {np.mean(E ** 2):.3f}"]


def left(F, nm):                                                         # F: columns, times (M - S)
    co = np.linalg.lstsq((F * LD[:, None])[half], E[half], rcond=None)[0]; e = E - (F * LD[:, None]) @ co; o = ~half; out.append(f"    {nm:58s} left {np.mean(e[o] ** 2) / np.mean(E[o] ** 2):.3f}  (rms {np.sqrt(np.mean(e[o] ** 2)):.3f} M)   coefficients {np.round(co, 2).tolist() if len(co) < 5 else ''}"); return co


one = np.ones_like(A); left(np.stack([(RL == 0) * 1.], 1), "dip at the maximum's place only"); left(np.stack([cos], 1), "cosine"); left(np.stack([one, cos], 1), "constant + cosine"); left(np.stack([one, cos, np.sin(np.radians(42.75) * (A - B))], 1), "constant + cosine with a free phase"); T = np.stack([(A == a) & (B == b) for a in range(3, 9) for b in range(3, 9)], 1) * 1.; left(T, "table(age, maximum's age)")
co = np.linalg.lstsq((np.stack([one, cos], 1) * LD[:, None])[half], E[half], rcond=None)[0]; cur = 1 + (np.stack([one, cos], 1) @ co) * LD
out.append("\nwith the curve C_i = M + (M - S)(alpha + beta cos): deficit against (C_i - x_i)+, x_i at least the floor; mean (sd)")
for nm, r in (("maximum", 0), ("runner-up", 1), ("other", 2)):
    i = (RL == r) & ~half; q = np.maximum(cur - XX, 0); out.append(f"    {nm:10s} deficit {DF[i].mean():+.2f} (sd {DF[i].std():.2f});  (C - x)+ {q[i].mean():+.2f};  difference {(DF - q)[i].mean():+.2f} (sd {(DF - q)[i].std():.2f});  correlation {np.corrcoef(DF[i], q[i])[0, 1] if r else np.nan:.2f}")
txt = "\n".join(out); print(txt); (HERE / "page_two_parts3.txt").write_text(txt + "\n", encoding="utf-8")
