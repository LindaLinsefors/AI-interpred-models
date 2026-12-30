"""Runner, 2026-12-30. The other numbers of ../what_it_remembers.md, all from the real network on N(0,1) sequences, M = maximum of the inputs read so far = 1, S > 0.2 M.
Remembered value r of an old input = (its score - score of a next input 0) / 61.8 after that next input 0 has been read = the next input that would get the same score.
1 remembered values after 4 to 9 inputs, by role (inputs at least 1 step old)    2 after a next input that is a new maximum    3 after a new runner-up at S + u (M - S)
4 what the largest remembered value names, and the network's accuracy.           python -B page_numbers.py <seed>  ->  page_numbers_<seed>.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

seed = int(sys.argv[1]); rng = np.random.default_rng(seed); X0 = sample(120_000, seed=seed); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); acc = {}
q = lambda v: f"mean {v.mean():+.3f}, rms {np.sqrt((v ** 2).mean()):.3f}, 10-90% [{np.quantile(v, .1):+.2f}, {np.quantile(v, .9):+.2f}]  (n {len(v):,})"


def floor(h):                                                            # input above which neuron 5 answers one step later
    lo, hi = np.full(len(h), -.5), np.full(len(h), 6.)
    for _ in range(18):
        x = (lo + hi) / 2; on = step(step(h, x), np.zeros(len(h)))[:, 5] > 0; hi, lo = np.where(on, x, hi), np.where(on, lo, x)
    return hi


def rem(h, t):                                                           # h after t inputs -> remembered values of x_0 .. x_{t-1}
    s = step(h, np.zeros(len(h))) @ U.T; return (s[:, 9 - t:9] - s[:, 9:]) / 61.8


add = lambda key, v: acc.setdefault(key, []).append(v)
for t in range(4, 10):
    x = X0[:, :t]; x = x[x.max(1) > .3]; x = x / x.max(1, keepdims=True); N = len(x); R = np.arange(N); h = np.zeros((N, 16)); F = np.zeros((N, t))
    for i in range(t):
        F[:, i] = floor(h) if i else 0; h = step(h, x[:, i])
    od = np.argsort(-x, 1); m, s = od[:, 0], od[:, 1]; S = x[R, s]; ok = S > .2; r = rem(h, t); aM, aS = t - 1 - m, t - 1 - s; two = ok & (aM >= 1) & (aS >= 1); tb = step(h, np.zeros(N)) @ U.T
    add("1 runner-up's r - S (both at least 1 step old)", (r[R, s] - S)[two]); add("1 maximum's r - S", (r[R, m] - S)[two]); add("1 runner-up's r - maximum's r", (r[R, s] - r[R, m])[two]); add("1 runner-up above maximum (share)", (r[R, s] > r[R, m])[two] * 1.)
    old = np.ones((N, t), bool); old[R, m] = old[R, s] = False; old[:, -1] = False; old &= ok[:, None]; ab = old & (x >= F); add("1 other inputs that were above the floor when they came: r - x", (r - x)[ab]); add("1 other inputs that were below it: r - floor then", (r - F)[old & (x < F)])
    add("1 the floor now, minus 0.75 S", (floor(h) - .75 * S)[two]); add("4 largest remembered value belongs to the true runner-up (share)", (r.argmax(1) == s)[two] * 1.); add("4 largest remembered value belongs to the input the network names now (share)", (r.argmax(1) == (h @ U.T)[:, 10 - t:].argmax(1))[two & (aS >= 1)] * 1.)
    if t < 9:
        y = 1.05 + rng.random(N); g = step(h, y); r2 = rem(g, t + 1); k = two; add("2 new maximum: old maximum's r - its true value", (r2[R, m] - 1)[k]); add("2 new maximum: old runner-up's r - S", (r2[R, s] - S)[k])
        g = step(g, np.zeros(N)); r3 = rem(g, t + 2) if t < 8 else None
        if r3 is not None:
            add("2 new maximum y, two steps after: its r - old maximum", (r3[:, t] - 1)[k]); add("2 new maximum, two steps after: old maximum's r - its true value", (r3[R, m] - 1)[k])
        u = rng.random(N); y = S + u * (1 - S); g = step(step(h, y), np.zeros(N))
        if t < 8:
            r4 = rem(g, t + 2); add("3 new runner-up y: its r - y (two steps after)", (r4[:, t] - y)[k])
            for nm, c in (("1 to 4", aM <= 4), ("5 or more", aM >= 5)):
                add(f"3 new runner-up y: maximum's r - y, maximum {nm} steps old", (r4[R, m] - y)[k & c]); add(f"3 new runner-up: rise of the maximum's r per rise of the runner-up (slope through 0), maximum {nm}", np.stack([(r4[R, m] - r[R, m])[k & c], (y - S)[k & c]]))
out = [f"seed {seed}; units of M"]
for key in sorted(acc):
    v = np.concatenate(acc[key], -1); out.append(f"{key:100s} " + (f"{v.mean():.3f}" if "share" in key else f"{(v[0] * v[1]).sum() / (v[1] ** 2).sum():.2f}" if "slope" in key else q(v)))
txt = "\n".join(out); print(txt); (HERE / f"page_numbers_{seed}.txt").write_text(txt + "\n", encoding="utf-8")
