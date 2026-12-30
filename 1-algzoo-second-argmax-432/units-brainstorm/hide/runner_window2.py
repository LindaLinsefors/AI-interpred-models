"""Runner, 2026-12-30 (angles). Two checks of the window rule, both proposed by Juniper with a prediction.

(1) The pointer's length right after a new maximum x: is it x - top (then remembered value + pointer = x, an identity), or x - M_old?   Regression of the clock's length (units of
    neuron 4's input weight, so that a lone 1 gives about 1) on (x - M_old), (M_old - top) and M_old - S;  one and two steps after arrival.   Identity predicts 1 : 1.
(2) An input BETWEEN top and maximum is only the runner-up, yet above the top: is it remembered at the top (Juniper: top - 0.03 x, to 0.02 x), below its own value?
    And how often is it then named, against inputs just below the top?
States: 6 inputs, S > 0.2 M, maximum at least 3 steps old for (2) (there the top sags).   Output: runner_window2.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402
from modes import coords                                                # noqa: E402

N, t0, K = 300_000, 6, 61.8; X = sample(N, seed=1701)[:, :t0]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); h = np.zeros((N, 16)); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0)
for t in range(t0):
    h = step(h, X[:, t])
od = np.argsort(-X, 1); S, aM = X[R, od[:, 1]], t0 - 1 - od[:, 0]; top = -(h @ W[4]) / w[4]; rng = np.random.default_rng(3); k = (S > .2) & (aM >= 1); out = [f"M = 1;  top by the maximum's age 1..5: " + "  ".join(f"{np.median(top[k & (aM == a)]):.3f}" for a in range(1, 6)), "", "(1) length of the clock after a new maximum x = 1.05 to 2 M"]
x = 1.05 + .95 * rng.random(N); g = step(h, x)
for d in (1, 2):
    g = step(g, np.zeros(N)); z = np.abs(coords(g)["clock"]) / w[4]
    for nm, c in (("x - M, M - top", [x - 1, 1 - top]), ("x - M, M - top, M - S", [x - 1, 1 - top, 1 - S]), ("x - top alone", [x - top]), ("x - M alone", [x - 1])):
        A = np.stack(c, 1)[k]; co = np.linalg.lstsq(A, z[k], rcond=None)[0]; e = z[k] - A @ co; out.append(f"    {d} step{'s' if d > 1 else ' '} after arrival, on {nm:24s} coefficients " + " ".join(f"{v:+.2f}" for v in co) + f"   rms error {np.sqrt(np.mean(e ** 2)):.3f} (length itself {np.sqrt(np.mean(z[k] ** 2)):.3f}), variance left {np.var(e) / np.var(z[k]):.3f}")
out += ["", "(2) a new runner-up around the top (maximum 3 to 5 steps old, S < top - 0.05)", "    x is                         n     remembered - x (mean, rms)   remembered - top (mean, rms)   named two steps later"]
k2 = (S > .2) & (aM >= 3) & (S < top - .05) & (top < .95); u = rng.random(N)
for nm, lo, hi in (("up to 0.05 below the top", top - .05, top), ("top to halfway to M", top, (1 + top) / 2), ("halfway to M, up to M - 0.01", (1 + top) / 2, np.full(N, .99)), ("M + 0.01 to M + 0.05", np.full(N, 1.01), np.full(N, 1.05))):
    x = lo + u * (hi - lo); g = step(step(h, x), np.zeros(N)); s = step(g, np.zeros(N)) @ U.T; v = (s[:, 7] - s[:, 9]) / K; ans = s.argmax(1); f = lambda e: f"{np.mean(e[k2]):+.3f}, {np.sqrt(np.mean(e[k2] ** 2)):.3f}"
    out.append(f"    {nm:28s} {k2.sum():6,d}        {f(v - x)}                {f(v - top)}                 {np.mean((ans == 7)[k2]):.3f}")
txt = "\n".join(out); print(txt); (HERE / "runner_window2.txt").write_text(txt + "\n", encoding="utf-8")
