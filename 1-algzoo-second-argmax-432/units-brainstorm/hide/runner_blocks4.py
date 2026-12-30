"""Runner, 2026-12-30 (units brainstorm, round 5). Are clock + short clock (43 deg, 43 deg) a mixed pair, like level + runner?

Cut the 13 non-pulse neurons in core C = {1, 6, 7, 8, 2} and belt B = {0, 3, 10..15}. The core hardly reads the belt.
Core alone has rates 0.959 | 0.933 @ 42 deg | 0.084 | 0.005; belt alone 1.025 | 0.996 @ 84 | -0.918 | 0.858 @ 127 | 0.815 @ 38.
(1) weights: turn the weak link belt -> core from 0 to 1 and follow the rates (at 0 the whole has exactly the rates of the two blocks).
(2) thresholds of 4, 1, 6, 7, 8 split by BLOCK coordinates instead of modes: core level, core rotation, core fast (0.084 and 0.005), belt, pulse neurons.
    rms and sd in natural states, units of M.
(3) which split isolates the hidden lead better?  Variance of the part / M left by (M - S) g(a), g = the same part after a single 1 (nothing
    fitted):  clock mode | clock + short + transient | core rotation | core rotation + core fast.
(4) what the block coordinates hold: fits on M, S (T): core level (as read by the thresholds), belt level 1.025 (as read by neuron 5 and by the scores).
(5) who reads the belt's own level and who reads the core's level: weights of neuron 5, newest place vs old places, thresholds.
Guesses: (3) core rotation leaves < 5% where the clock mode leaves 15-18%.  (4) core level = S + 0.65 (M - S) within a few %; belt level is
    mostly S (the floor) with little M.
Output: runner_blocks4.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402
from modes import IS_COMPLEX, LEFT, ORD, RIGHT                          # noqa: E402

o, RD, C, B = np.array(ORD), [4, 1, 6, 7, 8], [1, 6, 7, 8, 2], [0, 3, 10, 11, 12, 13, 14, 15]
Us, K = U[::-1], 61.8
step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)
polar = lambda v: "  ".join(f"{abs(z):.3f}@{np.degrees(np.angle(z)):.0f}" for z in sorted(v, key=lambda z: -abs(z)) if z.imag > -1e-9)
CB = C + B; A = W[np.ix_(CB, CB)]
out = ["(1) rates when the weights belt -> core are scaled by s"]
for s in (0, .1, .25, .5, .75, 1):
    D = A.copy(); D[:5, 5:] *= s; out.append(f"    s = {s:4}: {polar(np.linalg.eigvals(D))}")


def blockmodes(idx):
    lam, V = np.linalg.eig(W[np.ix_(idx, idx)]); return lam, V, np.linalg.inv(V)


lc, Vc, Lc = blockmodes(C); lb, Vb, Lb = blockmodes(B)
rot = [i for i in range(5) if abs(lc[i].imag) > 1e-6]; lev = int(np.argmin(abs(lc - .959))); fast = [i for i in range(5) if abs(lc[i]) < .2]
PC = {"core level": np.real(np.outer(Vc[:, lev], Lc[lev])), "core rotation": np.real(Vc[:, rot] @ Lc[rot]), "core fast": np.real(Vc[:, fast] @ Lc[fast])}
part = {k: (lambda h, P=P: -(h[:, C] @ P.T @ W[np.ix_(RD, C)].T) / w[RD]) for k, P in PC.items()}
part["belt"] = lambda h: -(h[:, B] @ W[np.ix_(RD, B)].T) / w[RD]
part["pulse"] = lambda h: -(h[:, [4, 5, 9]] @ W[np.ix_(RD, [4, 5, 9])].T) / w[RD]
PM = {k: (2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k])) for k in ("clock", "short", "trans")}
mode = lambda ks: (lambda h: -(h[:, o] @ sum(PM[k] for k in ks).T @ W[np.ix_(RD, o)].T) / w[RD])
part["clock mode"], part["clock + short + trans"] = mode(["clock"]), mode(["clock", "short", "trans"])
part["core rotation + fast"] = lambda h: part["core rotation"](h) + part["core fast"](h)

one = np.maximum(w, 0)[None]; g = {k: [] for k in part}
for a in range(1, 11):
    for k in part:
        g[k].append(part[k](one)[0])
    one = np.maximum(one @ W.T, 0)
g = {k: np.array(v) for k, v in g.items()}
Hs, info = [], []
for t in (4, 5, 6, 7, 8, 9):
    X = sample(40_000, seed=1600 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = step(h, X[:, s])
    q = np.sort(X, 1); M, S, T = q[:, -1], q[:, -2], np.maximum(q[:, -3], 0); k_ = S > .2 * M
    Hs.append(h[k_]); info.append(np.c_[M, S, T, t - X.argmax(1)][k_])
H = np.concatenate(Hs); M, S, T, a = np.concatenate(info).T; a = a.astype(int)
sh = {k: f(H) / M[:, None] for k, f in part.items()}
out += ["", f"(2) thresholds of {RD} split by block, units of M; n = {len(M):,}, S > 0.2 M"]
for k in ("core level", "core rotation", "core fast", "belt", "pulse"):
    out.append(f"    {k:16s} mean {np.round(sh[k].mean(0), 3)}   sd {np.round(sh[k].std(0), 3)}")
out += ["", "(3) variance of the part / M left by (M - S) g(a), nothing fitted;  sd of the part in brackets"]
for k in ("clock mode", "clock + short + trans", "core rotation", "core rotation + fast", "belt"):
    y = sh[k]; pred = (1 - S / M)[:, None] * g[k][a - 1]
    out.append(f"    {k:24s} " + "  ".join(f"{n}: {v:.3f} ({sd:.2f})" for n, v, sd in zip(RD, np.var(y - pred, axis=0) / np.var(y, axis=0), y.std(0))))


def fit(y, *c):
    X_ = np.stack(c, 1) / M[:, None]; co = np.linalg.lstsq(X_, y / M, rcond=None)[0]
    return co, np.var(y / M - X_ @ co) / np.var(y / M)


ucore, ubelt = np.real(H[:, C] @ Lc[lev]), np.real(H[:, B] @ Lb[int(np.argmin(abs(lb - 1.025)))])
# scale: core level as neuron 4's threshold reads it; belt level so that its fit has S-coefficient + M-coefficient = 1 at a tie
r4 = -np.real(W[4, C] @ Vc[:, lev]) / w[4]; tie = lambda co: co[0] + co[1]
out += ["", "(4) what the block levels hold: coefficient of M, S (share of variance of y / M left) | with T"]
for nm, y in (("core level, as the threshold of 4 reads it", ucore * r4), ("belt level, scaled to 1 at a tie", ubelt / tie(fit(ubelt, M, S)[0]))):
    c2, v2 = fit(y, M, S); c3, v3 = fit(y, M, S, T)
    out.append(f"    {nm:44s} {c2[0]:+.2f} M {c2[1]:+.2f} S ({v2:.3f}) | {c3[0]:+.2f} M {c3[1]:+.2f} S {c3[2]:+.2f} T ({v3:.3f})")
sc = tie(fit(ubelt, M, S)[0]); bl = int(np.argmin(abs(lb - 1.025)))
out += ["", "(5) weight on core level (units of the threshold of 4) | on belt level (units: 1 at a tie), per reader, in input units"]
readers = {f"threshold of {n}": (-W[n] / w[n]) for n in RD}; readers["neuron 5 (as a floor)"] = -W[5] / 18.01; readers["newest place vs old (as a bar)"] = (Us[1:9].mean(0) - Us[0]) / K
readers["neuron 9 (drive / 84)"] = W[9] / 84
for nm, v in readers.items():
    out.append(f"    {nm:32s} {np.real(v[C] @ Vc[:, lev]) / r4:+.3f} | {np.real(v[B] @ Vb[:, bl]) * sc:+.3f}")
txt = "\n".join(out); print(txt); (HERE / "runner_blocks4.txt").write_text(txt + "\n", encoding="utf-8")
