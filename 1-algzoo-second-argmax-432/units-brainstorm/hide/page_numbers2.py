"""Runner, 2026-12-30. Three more numbers of ../what_it_remembers.md: share of the other networks in which all four parts are clean; a new maximum against equation (1) one and two steps after
its arrival; how far the floor moves.   Output: page_numbers2.txt"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

R0 = [r for r in json.loads((HERE / "others" / "o19_cuts.json").read_text(encoding="utf-8")) if r["net"] and r["demand"] == 0]; out = []
for d in (2, 3, 4):
    r = [x for x in R0 if x["dp"] == d]; ok = [min(x["ex_now"], x["ex_then"], x["ru_now"], x["new"], x["xmax"]) >= .9 and max(x["ex_now_o"], x["ex_then_o"], x["new_o"], x["xmax_o"]) < .1 for x in r]
    fail = {k: np.mean([x[k] < .9 or x.get(k + "_o", 0) >= .1 for x in r]) for k in ("xmax", "ex_now", "ru_now", "ex_then", "new")}
    out.append(f"pointer {d}: {len(r)} networks, all four clean in {np.mean(ok):.2f};  list has {np.median([x['n'] - 4 - d for x in r]):.0f} numbers in the median;  share failing: " + ", ".join(f"{k} {v:.2f}" for k, v in fail.items()) + ";  medians " + ", ".join(f"{k} {np.median([x[k] for x in r]):.2f}" for k in fail))
rng = np.random.default_rng(1921); X = sample(200_000, seed=1921)[:, :6]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); h = np.zeros((N, 16)); z = np.zeros(N)
for t in range(6):
    h = step(h, X[:, t])
od = np.argsort(-X, 1); S = X[np.arange(N), od[:, 1]]; aM = 5 - od[:, 0]; k = (S > .2) & (aM >= 1)


def floor(h):
    lo, hi = np.full(N, -.5), np.full(N, 6.)
    for _ in range(18):
        x = (lo + hi) / 2; on = step(step(h, x), z)[:, 5] > 0; hi, lo = np.where(on, x, hi), np.where(on, lo, x)
    return hi


F = floor(h); y = 1.05 + rng.random(N); g = step(h, y); e = lambda v: f"mean {v.mean():+.3f}, rms {np.sqrt((v ** 2).mean()):.3f}"
for d in (1, 2, 3):
    g = step(g, z); s = g @ U.T; r = (s[:, 9 - d] - s[:, 9]) / 61.8; out.append(f"new maximum y, {d} step(s) after arrival: (r - old maximum) / y  {e(((r - 1) / y)[k])};   old maximum: " + e((((g @ U.T)[np.arange(N), 9 - d - 1 - aM] - s[:, 9]) / 61.8 - 1)[k]))
g = step(step(h, y), z); out.append(f"floor after a new maximum, over the old maximum: median {np.median(floor(g)[k]):.3f}")
u = rng.random(N); y = S + u * (1 - S); g = step(step(h, y), z); f1 = (floor(g) - F)[k]; b = (y - F)[k]; out.append(f"new runner-up: floor's rise over (x - F), slope through 0 {(f1 * b).sum() / (b ** 2).sum():.2f}")
j = k & (F < S - .02); y = F + u * (S - F); g = step(step(h, y), z); f1 = (floor(g) - F)[j]; b = (y - F)[j]; out.append(f"input between floor and runner-up: slope {(f1 * b).sum() / (b ** 2).sum():.2f}")
txt = "\n".join(out); print(txt); (HERE / "page_numbers2.txt").write_text(txt + "\n", encoding="utf-8")
