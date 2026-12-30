"""Runner, 2026-12-30 (units brainstorm, round 4). Is the unit 'runner minus 2.2 x level'?

Neuron 5's drive reads the runner and the level coordinate with weights in the ratio 1 : -2.2, the newest place's score 1 : -2.7
(runner_two_levels.txt, weights only).  The runner coordinate holds about 1.9 M + 5.5 S, the level about 0.94 M (report_v2).
If M cancels in the combination, what is left is a multiple of S: the floor.
(1) natural states, S > 0.2 M: regressions of level, runner and runner - q level on M and S, and on M, S, S_prev (runner-up just before
    the last event, positive part); the q for which the coefficient of M is exactly 0, against the q's from the weights.
(2) how far the floor (bisection) and the plane's reading move toward a new runner-up x, by e = age of the maximum when x arrives.
Guess before running: M cancels at q = 2.0 +- 0.3; the floor's share of the way falls from 0.7 at e = 2, 3 to 0.2 at e = 6, 7.
Output: runner_floor_unit.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import W, sample, w                                         # noqa: E402
from modes import LEFT, ORD, RIGHT                                      # noqa: E402

o = np.array(ORD); step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)
z = lambda h, k: np.real(h[:, o] @ LEFT[k]) / w[4]
q5 = -np.real(W[5][o] @ RIGHT["level"]) / np.real(W[5][o] @ RIGHT["runner"])


def floor(h, M):
    lo, hi = -3 * M, -(h @ W[4]) / w[4] - 1e-9
    for _ in range(26):
        mid = (lo + hi) / 2; up = step(h, mid) @ W[5] > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


D = {k: [] for k in ("M", "S", "R", "lv", "ru", "F", "quiet")}; E = {k: [] for k in ("F", "F2", "p", "p2", "x", "S", "M", "e")}
for t in (5, 6, 7, 8):
    X = sample(60_000, seed=1450 + t)[:, :t + 1]; n = len(X); h = np.zeros((n, 16)); M = np.full(n, -9.0); S = np.full(n, -9.0); R = np.full(n, -9.0); am = np.zeros(n, int); ev = np.zeros(n, int)
    for s in range(t):
        x = X[:, s]; h = step(h, x); nm, ns = x > M, (x > S) & (x <= M)
        R = np.where(nm | ns, S, R); S = np.where(nm, M, np.where(ns, x, S)); M = np.where(nm, x, M); am = np.where(nm, 0, am + 1); ev = np.where(nm | ns, 0, ev + 1)
    k = S > 0.2 * M; lv, ru, F = z(h, "level"), z(h, "runner"), floor(h, M)
    for key, v in zip(D, (M, S, np.maximum(R, 0), lv, ru, F, ev)):
        D[key].append(v[k])
    x = X[:, t]; j = k & (x > S) & (x < M); h2 = step(h[j], x[j])
    for key, v in zip(E, (F[j], floor(h2, M[j]), (ru - q5 * lv)[j], z(h2, "runner") - q5 * z(h2, "level"), x[j], S[j], M[j], am[j] + 1)):
        E[key].append(v)
M, S, R, lv, ru, F, ev = (np.concatenate(D[k]) for k in D); q2 = ev >= 1


def fit(y, *c, k=q2):
    A = np.stack(c, 1)[k] / M[k][:, None]; v = y[k] / M[k]; co = np.linalg.lstsq(A, v, rcond=None)[0]
    return " ".join(f"{u:+.2f}" for u in co), co, np.var(y[k] - A @ co * M[k]) / np.var(y[k])


out = [f"(1) n = {q2.sum():,} natural states, 5..8 inputs read, S > 0.2 M, last event at least one step ago; coordinates in units of w_4; share of variance left in brackets",
       f"    from the weights: neuron 5 reads runner - {q5:.2f} level", "                                       on M, S                        on M, S, S_prev"]
c_l, c_r = fit(lv, M, S)[1], fit(ru, M, S)[1]
for nm, y in (("level", lv), ("runner", ru), (f"runner - {q5:.2f} level", ru - q5 * lv), ("floor F by bisection", F)):
    a, _, r = fit(y, M, S); b, _, r2 = fit(y, M, S, R); out.append(f"    {nm:28s}   {a} ({r:.3f})        {b} ({r2:.3f})")
out.append(f"    coefficient of M is 0 at runner - q level with q = {c_r[0] / c_l[0]:.2f}")
F, F2, p, p2, x, S, M, e = (np.concatenate(E[k]) for k in E)
s = lambda a, b, k: np.linalg.lstsq((b / M)[k][:, None], (a / M)[k], rcond=None)[0][0]
sc = 1 / np.linalg.lstsq((S / M)[:, None], (p / M), rcond=None)[0][0]
out += ["", "(2) a new runner-up x (S < x < M): share of the way moved, by e = age of the maximum when x arrives",
        "    floor F, of the way from old F to x:                 " + "  ".join(f"{a}: {s(F2 - F, x - F, e == a):.2f}" for a in range(1, 8)) + f"   all {s(F2 - F, x - F, e > 0):.2f}",
        "    runner - q level (scaled to S), per unit of x - S:   " + "  ".join(f"{a}: {sc * s(p2 - p, x - S, e == a):.2f}" for a in range(1, 8)) + f"   all {sc * s(p2 - p, x - S, e > 0):.2f}"]
txt = "\n".join(out); print(txt); (HERE / "runner_floor_unit.txt").write_text(txt + "\n", encoding="utf-8")
