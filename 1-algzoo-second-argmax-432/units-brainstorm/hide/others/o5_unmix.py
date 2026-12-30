"""Runner, 2026-12-30 (angle 'Other networks'). Step 5: does OUR network hold the runner-up itself, in one fixed direction?

Many of the best networks have one neuron with threshold S (p = 0 at every age) and one with threshold M (p = 1).  Ours has none, but its thresholds obey
theta_n = S + p_n(a) (M - S), so a fixed combination sum c_n theta_n with sum c_n = 1 and sum c_n p_n(a) = 0 for all ages a would be S, and one with
sum c_n p_n(a) = 1 would be M.  c is computed from the response to a single 1 only (ages 1..9), with a small ridge; nothing is fitted on random sequences.
theta_n = -W[n].h / w[n]: a fixed linear reading of the state.
(1) the combinations and how well they work on natural states (S > 0.2 M, 3..9 inputs read): error / M: median, 80% range, rms; by age of the maximum; and right at
    an event (the newest input is the new maximum / runner-up).
(2) compare: runner coordinate scaled to S (best single factor), runner - 2.19 level (the floor reading), and the best linear reading of all 16 neurons (fitted on
    other sequences; the ceiling).
(3) the other two directions: lead * cos, lead * sin of the clock angle, same construction.
Guess: S within rms 0.06 M at all ages, M within 0.05; the runner coordinate 0.15 or worse; no lag at an event for S.
Output: o5_unmix.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "mechanistic-report" / "hide"))
from common import W, sample, w                                         # noqa: E402
from modes import LEFT, ORD                                             # noqa: E402

HERE, o, RD = Path(__file__).resolve().parent, np.array(ORD), [4, 1, 6, 7, 8]
step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0); th = lambda h: -(h @ W[RD].T) / w[RD]
one = np.maximum(w, 0)[None]; p = []
for a in range(1, 10):
    p.append(th(one)[0]); one = np.maximum(one @ W.T, 0)
p = np.array(p); ph = np.radians(42.75) * np.arange(1, 10)


def combo(target, total, ridge):
    """min |p c - target|^2 + ridge |c|^2 with sum c = total"""
    n = p.shape[1]; K = np.zeros((n + 1, n + 1)); K[:n, :n] = p.T @ p + ridge * np.eye(n); K[:n, n] = K[n, :n] = 1
    return np.linalg.solve(K, np.r_[p.T @ target, total])[:n]


def states(seed, ts=(3, 4, 5, 6, 7, 8, 9), N=30_000):
    out = []
    for t in ts:
        X = sample(N, seed=seed + t)[:, :t]; h = np.zeros((N, 16))
        for s in range(t):
            h = step(h, X[:, s])
        q = np.argsort(-X, 1); R = np.arange(N); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = S > .2 * M
        out.append(np.c_[h, M, S, t - q[:, 0], t - q[:, 1]][k])
    return np.concatenate(out)


D = states(3000); h, (M, S, a, b) = D[:, :16], D[:, 16:].T; T = th(h); out = [f"{len(D):,} natural states, 3..9 inputs read, S > 0.2 M; age 1 = the newest input"]
q3 = lambda e: f"median {np.median(e):+.3f} [{np.quantile(e, .1):+.3f}, {np.quantile(e, .9):+.3f}], rms {np.sqrt(np.mean(e ** 2)):.3f}"
var = lambda y, s: np.var((y - s) / M) / np.var(s / M)
for ridge in (.003, .03, .1):
    cS, cM = combo(np.zeros(9), 1, ridge), combo(np.ones(9), 1, ridge); out += ["", f"ridge {ridge}:  c(S) = {np.round(cS, 2)}, sum c p(a) = {np.round(p @ cS, 2)};   c(M) = {np.round(cM, 2)}, {np.round(p @ cM, 2)}   (order {RD})"]
    for nm, c, tr in (("S", cS, S), ("M", cM, M)):
        e = (T @ c - tr) / M; out.append(f"    {nm}: error / M {q3(e)};  share of the variance of S / M left {var(T @ cS, S):.3f}" if nm == "S" else f"    {nm}: error / M {q3(e)}")
    e = (T @ cS - S) / M; out.append("    S, rms by age of the maximum 1..8: " + " ".join(f"{np.sqrt(np.mean(e[a == k] ** 2)):.3f}" for k in range(1, 9)) + f";  newest input is the new maximum {q3(e[a == 1])};  is the new runner-up {q3(e[b == 1])}")
D2 = states(4000); z = lambda H, k: np.real(H[:, o] @ LEFT[k]); out += ["", "for comparison, readings of S (error / M; share of the variance of S / M left)"]
for nm, f in (("runner coordinate, best factor", lambda H: z(H, "runner")), ("runner - 2.19 level, best factor", lambda H: z(H, "runner") - 2.19 * z(H, "level"))):
    v2 = f(D2[:, :16]) / D2[:, 16]; g = (v2 @ (D2[:, 17] / D2[:, 16])) / (v2 @ v2); e = (g * f(h) - S) / M; out.append(f"    {nm:42s} {q3(e)}; {var(g * f(h), S):.3f}")
for nm, idx in (("best linear reading, comparators + 2 + 4", [1, 6, 7, 8, 2, 4]), ("best linear reading, all 16", list(range(16)))):
    co = np.linalg.lstsq(D2[:, idx] / D2[:, 16:17], D2[:, 17] / D2[:, 16], rcond=None)[0]; e = (h[:, idx] @ co - S) / M; out.append(f"    {nm:42s} {q3(e)}; {var(h[:, idx] @ co, S):.3f}")
out += ["", "the arrow: combinations with sum c = 0 and sum c p(a) = cos / sin(42.75 deg a), ridge 0.03, against (M - S) cos / sin"]
for nm, g in (("cos", np.cos), ("sin", np.sin)):
    c = combo(g(ph), 0, .03); y, tr = T @ c, (M - S) * g(np.radians(42.75) * a); out.append(f"    {nm}: c = {np.round(c, 2)}, sum c p(a) = {np.round(p @ c, 2)};  error / M {q3((y - tr) / M)}, share of variance left {np.var((y - tr) / M) / np.var(tr / M):.3f}")
txt = "\n".join(out); print(txt); (HERE / "o5_unmix.txt").write_text(txt + "\n", encoding="utf-8")
