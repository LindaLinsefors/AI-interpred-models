"""Runner, 2026-12-30 (units brainstorm, round 4). Kestrel's two levels (view.md in 'Fresh eyes'), recomputed with my own code.

(1) weights only: how each reader reads the level and the runner coordinate.  Reader n's threshold for the next input is
    -(W[n] . h)/w[n];  its part from mode k is c_nk zeta_k, c_nk = -(W[n, N] . r_k)/w[n].  For the scores: (newest place - mean of the
    old places) / 61.8.  Neuron 5 has no input weight to speak of: its drive is divided by 18.0 (its response to the last input).
    If there are two fixed readings in the level-runner plane, the ratio c_runner / c_level takes only two values.
(2) those two readings on natural states:  top = common reading of neurons 4, 6, 7, 8;  floor = reading of neuron 5.  Fits on M, S, T;
    correlation with M and with F (F = the input above which neuron 5 responds, by bisection).  How much of F the plane alone gives.
(3) how F moves over one step, by kind of input: slope of (new F - old F) on (x - old F) for F < x < M; new maximum: new F against
    old M and x; low inputs: change.   Kestrel: 0.6 of the way; old top - 0.16 x; stays.
(4) functional test of 'the tracker runs by itself': level, runner, clock, echo + neurons 4, 5, 9 simulated alone (clips of the four
    comparators only).  Its on/off decisions and activities of neurons 1, 6, 7, 8, 4 are then written into the real network at every
    step: accuracy, and answers changed.  Same with the short clock added.   Guess: 80 +- 5% unchanged for the first.
Output: runner_two_levels.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, ORD, RIGHT                   # noqa: E402

Us, K = U[::-1], 61.8
o = np.array(ORD); step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)
rd = {f"threshold of {n}": -W[n][o] / w[n] for n in (4, 7, 6, 8, 1)}
rd["neuron 5 (as a floor)"] = -W[5][o] / 18.01
rd["newest place vs old (as a bar)"] = (Us[1:9].mean(0) - Us[0])[o] / K
out = ["(1) weights only: reading of level | runner (per unit of the coordinate) and runner / level"]
for nm, v in rd.items():
    a, b = np.real(v @ RIGHT["level"]), np.real(v @ RIGHT["runner"]); out.append(f"    {nm:32s} {a:+.4f} | {b:+.4f}   ratio {b / a:+.2f}")
z = lambda h, k: np.real(h[:, o] @ LEFT[k])


def floor(h, M):
    lo, hi = -3 * M, -(h @ W[4]) / w[4] - 1e-9
    for _ in range(26):
        mid = (lo + hi) / 2; up = step(h, mid) @ W[5] > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return hi


st = {k: [] for k in "MSTFtf"}; mv = {k: [] for k in ("F", "F2", "x", "M", "S")}
top_v = np.mean([rd[f"threshold of {n}"] for n in (4, 7, 6, 8)], 0); a4, b4 = np.real(top_v @ RIGHT["level"]), np.real(top_v @ RIGHT["runner"])
a5, b5 = np.real(rd["neuron 5 (as a floor)"] @ RIGHT["level"]), np.real(rd["neuron 5 (as a floor)"] @ RIGHT["runner"])
for t in (4, 5, 6, 7, 8):
    X = sample(40_000, seed=1430 + t)[:, :t + 1]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = step(h, X[:, s])
    q = np.sort(X[:, :t], 1); M, S, T = q[:, -1], q[:, -2], np.maximum(q[:, -3], 0); k = S > 0.2 * M
    h, M, S, T, x = h[k], M[k], S[k], T[k], X[k, t]; F = floor(h, M); lv, ru = z(h, "level"), z(h, "runner")
    for key, v in zip("MSTFtf", (M, S, T, F, a4 * lv + b4 * ru, a5 * lv + b5 * ru)):
        st[key].append(v)
    for key, v in zip(mv, (F, floor(step(h, x), np.maximum(M, x)), x, M, S)):
        mv[key].append(v)
M, S, T, F, top, fl = (np.concatenate(st[k]) for k in "MSTFtf")
fit = lambda y, *c: (lambda A: (lambda co: (co, 1 - np.var((y - A @ co) / M) / np.var(y / M)))(np.linalg.lstsq(A / M[:, None], y / M, rcond=None)[0]))(np.stack(c, 1))
out += ["", f"(2) n = {len(M):,} natural states, 4..8 inputs read, S > 0.2 M"]
for nm, y in (("top reading of the plane", top), ("floor reading of the plane", fl), ("F by bisection", F)):
    c3, r3 = fit(y, M, S, T)
    out.append(f"    {nm:28s} = {c3[0]:+.2f} M {c3[1]:+.2f} S {c3[2]:+.2f} T (R2 of y / M: {r3:.3f});  corr with M {np.corrcoef(y, M)[0, 1]:.3f}, S {np.corrcoef(y, S)[0, 1]:.3f}, F {np.corrcoef(y, F)[0, 1]:.3f};  corr of y / M with S / M {np.corrcoef(y / M, S / M)[0, 1]:.3f}")
out.append(f"    (S - F) / M: median {np.median((S - F) / M):.3f}, sd {np.std((S - F) / M):.3f}   (Kestrel 0.16 +- 0.08)")
F, F2, x, M, S = (np.concatenate(mv[k]) for k in mv); q3 = lambda v: f"{np.median(v):+.3f} [{np.quantile(v, .1):+.3f}, {np.quantile(v, .9):+.3f}]"
lo, ca, nw = x < F, (x > F) & (x < M), x > M
sl = lambda k: np.linalg.lstsq(((x - F) / M)[k][:, None], ((F2 - F) / M)[k], rcond=None)[0][0]
c2 = np.linalg.lstsq(np.c_[M, x][nw] / x[nw][:, None], (F2 / x)[nw], rcond=None)[0]
out += ["", f"(3) the floor over one step, units of M:  low input {q3(((F2 - F) / M)[lo])};  F < x < S: moves {sl((x > F) & (x < S)):.2f} of the way to x;  S < x < M: {sl((x > S) & (x < M)):.2f};  both {sl(ca):.2f}",
        f"    new maximum: new F = {c2[0]:+.2f} old M {c2[1]:+.2f} x,  residual / x {q3((F2 / x)[nw] - (np.c_[M, x][nw] / x[nw][:, None]) @ c2)}"]

C = [1, 6, 7, 8]; N = 100_000; X = sample(N, seed=1440); y = np.argsort(X, 1)[:, -2]; pulse = [4, 5, 9]; ci = [ORD.index(n) if isinstance(ORD, list) else int(np.where(o == n)[0][0]) for n in C]
hr = np.zeros((N, 16))
for t in range(10):
    hr = step(hr, X[:, t])
base = (hr @ U.T).argmax(1); out += ["", f"(4) {N:,} sequences; real network {np.mean(base == y):.3f}"]
for lab, keep in (("level, runner, clock, echo", ("level", "runner", "clock", "echo")), ("+ short clock", ("level", "runner", "clock", "echo", "short")), ("+ short clock, transient", ("level", "runner", "clock", "echo", "short", "trans")), ("all modes (check)", tuple(NAMES))):
    P = sum((2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k])) for k in keep)
    g = np.zeros((N, 13)); p = np.zeros((N, 3)); hh = np.zeros((N, 16)); same = np.zeros(5)
    clip = list(range(13)) if lab.startswith("all") else ci
    for t in range(10):
        pre = g @ W[np.ix_(o, o)].T + p @ W[np.ix_(o, pulse)].T + X[:, t, None] * w[o]; pp = g @ W[np.ix_(pulse, o)].T + p @ W[np.ix_(pulse, pulse)].T + X[:, t, None] * w[pulse]
        act = pre.copy(); act[:, clip] = np.maximum(act[:, clip], 0); p = np.maximum(pp, 0); g = act @ P.T
        real = step(hh, X[:, t]); new = real.copy(); new[:, C] = np.maximum(pre[:, ci], 0); new[:, 4] = p[:, 0]
        same += np.array([np.mean((new[:, n] > 0) == (real[:, n] > 0)) for n in (1, 6, 7, 8, 4)]) / 10; hh = new
    a = (hh @ U.T).argmax(1)
    out.append(f"    loop of {lab:28s} drives neurons 1, 6, 7, 8, 4: accuracy {np.mean(a == y):.3f}, same answer {np.mean(a == base):.3f};  on/off as the network would decide from the same state (1, 6, 7, 8, 4) {np.round(same, 3)}")
txt = "\n".join(out); print(txt); (HERE / "runner_two_levels.txt").write_text(txt + "\n", encoding="utf-8")
