"""Runner, 2026-12-30 (angles; idea from Juniper's juniper_45 and Kestrel's 'cap').  One rule for what an input is remembered as when it arrives:

    remembered value one step after arrival = x clipped to the window [floor, top];    hidden excess = (x - top)+   (goes to the pointer)

top = threshold of neuron 4 before x arrives (about the maximum so far), floor = the input value above which neuron 5 answers one step later, both read off the state BEFORE x.
Remembered value = (score of x's place - score of a next input 0) / 61.8 after ONE more input of 0 (so x is one step old), and after two and four.
Errors in units of the larger of M_before and x, by zone.  Rivals: units.md eq. (1): max(x, floor) and S - 0.11 M for a new maximum;  min(x, top) without floor;  max(x, floor) without top.
And the release: (remembered value of the old maximum after the new one) = top + its own hidden excess?   test: old maximum's remembered value + stored excess against its true value.
Guess: clipped rule rms 0.05 or less in each zone at one step; at four steps 0.08.
Output: runner_window.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

N, t0 = 200_000, 5; X = sample(N, seed=1501); R = np.arange(N); h = np.zeros((N, 16)); K = 61.8
step = lambda h, x: np.maximum(np.asarray(x)[:, None] * w + h @ W.T, 0) if np.ndim(x) else np.maximum(x * w + h @ W.T, 0)
for t in range(t0):
    h = step(h, X[:, t])
od = np.argsort(-X[:, :t0], 1); M, S = X[R, od[:, 0]], X[R, od[:, 1]]; aM, aS = t0 - 1 - od[:, 0], t0 - 1 - od[:, 1]; top = -(h @ W[4]) / w[4]
lo, hi = np.full(N, -.5), np.full(N, 6.)
for _ in range(22):                                                      # floor: smallest x that makes neuron 5 answer one step later
    x = (lo + hi) / 2; on = step(step(h, x), 0.)[:, 5] > 0; hi, lo = np.where(on, x, hi), np.where(on, lo, x)
floor = hi; k = (S > .2 * M) & (aM >= 1); x = X[:, t0] * 1.0; big = R % 3 == 0; x = np.where(big, M * (1 + np.random.default_rng(1).random(N)), x)          # a third of the inputs: new maxima up to 2 M
C = np.maximum(M, x); g = step(h, x); out = [f"{k.sum():,} states after {t0} inputs (S > 0.2 M); errors in units of max(M, x)", f"top against M: {np.median((top / M)[k]):.3f} [{np.quantile((top / M)[k], .1):.3f}, {np.quantile((top / M)[k], .9):.3f}];  floor against S: {np.median((floor / S)[k]):.3f} [{np.quantile((floor / S)[k], .1):.3f}, {np.quantile((floor / S)[k], .9):.3f}]", ""]
clip = np.minimum(np.maximum(x, floor), top); eq1 = np.where(x > M, S - .11 * M, np.maximum(x, floor)); eq1 = np.where(x > M, M - .11 * x, eq1)                 # after a new maximum the runner-up is the old maximum
zones = {"below the floor": x < floor, "floor to runner-up": (x >= floor) & (x < S), "runner-up to top": (x >= S) & (x < top), "above the top": x >= top, "   above, up to 1.2 top": (x >= top) & (x < 1.2 * top), "   above 1.5 top": x > 1.5 * top}
rows = {}
for steps in (1, 2, 4):
    g = step(g, 0.) if steps in (1, 2) else step(step(g, 0.), 0.); s = g @ U.T; v = (s[:, 9 - steps] - s[:, 9]) / K; rows[steps] = v
    out.append(f"{steps} step{'s' if steps > 1 else ''} after arrival:   zone                      share   x clipped to [floor, top]: mean, rms  |  max(x, floor)  |  min(x, top)  |  units.md eq. (1)")
    for nm, z in zones.items():
        i = k & z; e = lambda p: ((v - p) / C)[i]; r = lambda p: np.sqrt(np.mean(e(p) ** 2)); out.append(f"                          {nm:26s} {i.sum() / k.sum():.2f}         {e(clip).mean():+.3f}, {r(clip):.3f}               |     {r(np.maximum(x, floor)):.3f}      |    {r(np.minimum(x, top)):.3f}     |    {r(eq1):.3f}")
# release: a new maximum y arrives after x; what does x's place show then, if x was above the top (hidden excess) or not?
g = step(step(h, x), 0.); y = 1.4 * C; g2 = step(step(g, y), 0.); s = g2 @ U.T; v = (s[:, 7 - 0] - s[:, 9]) / K; v = (s[:, 6] - s[:, 9]) / K; out += ["", "x arrives, a zero, then a new maximum 1.4 max(M, x), a zero: remembered value of x's place now, against x and against the value before the release"]
for nm, z in zones.items():
    i = k & z; q = lambda a: f"{np.mean(a[i]):+.3f}, {np.sqrt(np.mean(a[i] ** 2)):.3f}"; out.append(f"    {nm:26s}  minus x: {q((v - x) / C)}   |   minus remembered value before: {q((v - rows[1]) / C)}   |   hidden excess (x - top)+: {np.mean((np.maximum(x - top, 0) / C)[i]):.3f}")
txt = "\n".join(out); print(txt); (HERE / "runner_window.txt").write_text(txt + "\n", encoding="utf-8")
