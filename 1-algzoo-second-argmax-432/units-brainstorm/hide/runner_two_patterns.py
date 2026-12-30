"""Runner, 2026-12-30 (units brainstorm, round 5). Level and runner = sum and difference of two patterns: c on the core {1, 6, 7, 8, 2}, b on the belt.
Take c, b = the blocks' own slow eigenvectors and fit the plane part of the state, level * r_level + runner * r_runner = u_c c + u_b b (share of its
length missed is printed).  What do u_c and u_b hold, and who reads them?
(1) fits of u_c and u_b on M, S (and F = neuron 5's level); states with the last event at least 2 steps ago, S > 0.2 M; variance left raw | after dividing by M.
(2) weights: each reader's coefficient on c and b, scaled so that u_c = 1 and u_b = 1 mean one input unit (fits below: coefficient of M set to 1).
Guess: u_c = S + about 0.7 (M - S); u_b = k (M - c S) with c = 0.65; neuron 4, 9 and the comparators read c only (b below 0.1), neuron 5 and the newest
place read both.
Output: runner_two_patterns.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402
from modes import LEFT, ORD, RIGHT                                      # noqa: E402

o, C, B = np.array(ORD), [1, 6, 7, 8, 2], [0, 3, 10, 11, 12, 13, 14, 15]
step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)


def slow(idx, z):
    lam, V = np.linalg.eig(W[np.ix_(idx, idx)]); v = np.real(V[:, int(np.argmin(abs(lam - z)))]); f = np.zeros(16); f[idx] = v / np.linalg.norm(v); return f


c, b = slow(C, .959), slow(B, 1.025); c *= np.sign(c.sum()); b *= np.sign(b.sum())
Rl, Rr = np.zeros(16), np.zeros(16); Rl[o], Rr[o] = np.real(RIGHT["level"]), np.real(RIGHT["runner"])
co = np.linalg.lstsq(np.c_[c, b], np.c_[Rl, Rr], rcond=None)[0]
out = [f"level pattern = {co[0, 0]:+.2f} c {co[1, 0]:+.2f} b (length missed {np.linalg.norm(Rl - np.c_[c, b] @ co[:, 0]) / np.linalg.norm(Rl):.2f});   runner pattern = {co[0, 1]:+.3f} c {co[1, 1]:+.3f} b (missed {np.linalg.norm(Rr - np.c_[c, b] @ co[:, 1]) / np.linalg.norm(Rr):.2f})"]


def floor(h, M):
    lo, hi = -3 * M, -(h @ W[4]) / w[4] - 1e-9
    for _ in range(26):
        mid = (lo + hi) / 2; up = step(h, mid) @ W[5] > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


rows = []
for t in (4, 5, 6, 7, 8):
    X = sample(40_000, seed=1900 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = step(h, X[:, s])
    q = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = (S > .2 * M) & (np.maximum(q[:, 0], q[:, 1]) <= t - 2)
    z = np.c_[np.real(h[:, o] @ LEFT["level"]), np.real(h[:, o] @ LEFT["runner"])] @ co.T
    rows.append(np.c_[z, M, S, floor(h, np.maximum(M, 1e-3))][k])
uc, ub, M, S, F = np.concatenate(rows).T


def fit(y, *v):
    A = np.stack(v, 1); g = lambda A, y: (lambda s: (s, np.var(y - A @ s) / np.var(y)))(np.linalg.lstsq(A, y, rcond=None)[0])
    return g(A / M[:, None], y / M)[0], np.var(y - A @ g(A / M[:, None], y / M)[0]) / np.var(y), g(A / M[:, None], y / M)[1]


out += ["", f"(1) n = {len(M):,}"]; scale = {}
for nm, y in (("u_c (core pattern)", uc), ("u_b (belt pattern)", ub)):
    s2, r2, m2 = fit(y, M, S); s3, r3, m3 = fit(y, M, F); s4, r4, m4 = fit(y, M, S, F); scale[nm[:3]] = s2[0] + (s2[1] if nm[2] == "c" else 0)
    out.append(f"    {nm}: = {s2[0]:+.2f} M {s2[1]:+.2f} S = {s2[0]:+.2f} (M {s2[1] / s2[0]:+.2f} S), left {r2:.3f} | {m2:.3f};   on M, F: ratio {s3[1] / s3[0]:+.2f}, left {r3:.3f} | {m3:.3f};   on M, S, F left {r4:.3f} | {m4:.3f}")
    print(out[-1])
out += ["", "(2) weights: coefficient on the core pattern | on the belt pattern, in input units (u_c = 1 for M = S = 1; u_b = 1 for M = 1, S = 0)"]
rd = {f"threshold of {n}": -W[n] / w[n] for n in (4, 7, 6, 8, 1)}
rd["neuron 9 (drive / -84)"] = -W[9] / 84; rd["neuron 5 (as a floor)"] = -W[5] / 18.01; rd["newest place vs old (as a bar)"] = (U[::-1][1:9].mean(0) - U[::-1][0]) / 61.8
for nm, v in rd.items():
    out.append(f"    {nm:32s} {v @ c * scale['u_c']:+.2f} | {v @ b * scale['u_b']:+.2f}")
fi, se = uc / scale["u_c"], ub / scale["u_b"]; y = F / M; d = (F - fi + se) / M
A = np.c_[fi, se] / M[:, None]; cf = np.linalg.lstsq(A, y, rcond=None)[0]; A1 = np.c_[A, np.ones(len(y))]; cg = np.linalg.lstsq(A1, y, rcond=None)[0]
out += ["", f"(3) the measured floor F against first - second:  corr {np.corrcoef(F, fi - se)[0, 1]:.3f} raw;  (F - first + second) / M: median {np.median(d):+.3f} [{np.quantile(d, .1):+.3f}, {np.quantile(d, .9):+.3f}]",
        f"    fit F / M = {cf[0]:+.2f} first {cf[1]:+.2f} second: {np.var(y - A @ cf) / np.var(y):.3f} left;  with a constant {cg[0]:+.2f} {cg[1]:+.2f} {cg[2]:+.2f}: {np.var(y - A1 @ cg) / np.var(y):.3f} left;  S alone: {np.var(y - (S / M) * ((S / M) @ y) / ((S / M) @ (S / M))) / np.var(y):.3f}",
        f"    level / w4 = {(level_co := np.linalg.inv(co)[0] * [scale['u_c'], scale['u_b']] / w[4])[0]:+.2f} first {level_co[1]:+.2f} second;   runner / w4 = {(run_co := np.linalg.inv(co)[1] * [scale['u_c'], scale['u_b']] / w[4])[0]:+.2f} first {run_co[1]:+.2f} second"]
txt = "\n".join(out); print(txt); (HERE / "runner_two_patterns.txt").write_text(txt + "\n", encoding="utf-8")
