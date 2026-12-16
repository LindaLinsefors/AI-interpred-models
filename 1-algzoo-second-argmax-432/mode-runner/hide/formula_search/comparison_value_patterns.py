"""W5 (Runner, 2026-12-12): Juniper's split of the comparison value x* by mode (v_juniper/comparison_value_by_mode.py),
read inside every common on/off pattern instead of only the most common one of two age cells.

Same construction: x* (smallest next input whose answer names the new input) by bisection; at x*, x* = g . h_t exactly,
g fixed within one on/off pattern D and one best-other entry j.  Split h_t into parts (runner, level, clock, the four
tape modes, the two fast modes, the pulse neurons), regress each part's contribution g . part on (M_t, S_t, S_prev+)
inside each group (kind, e, a_new, pattern, j) with >= 400 states, then average the coefficients over groups, weighted by
their number of states.  Printed per kind and e: the share of states covered, the weighted mean coefficients of each part,
and the weighted spread (sd over groups) of the runner and tape coefficients on S_prev+.
Prediction written before running (from Juniper's two patterns): the runner part's coefficient on S_prev+ grows with e
(about 0.05 at e <= 3, about 0.4 at e = 5 after a new runner-up), the tape parts cancel most of it, and x* itself has
|coefficient on S_prev+| <= 0.1 except after an overtaking at e = 5-6.
Output: comparison_value_patterns.txt.   Run: python -B comparison_value_patterns.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2] / "mechanistic-report" / "hide")]
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from common import ORD, U, W, w                                    # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT                   # noqa: E402

ORD = np.array(ORD)
GROUPS = {"runner": ["runner"], "level": ["level"], "clock": ["clock"], "tape": ["h2", "alt", "h3", "short"],
          "fast": ["trans", "echo"], "pulses": ["neuron 4", "neuron 5", "neuron 9"]}
X, t = natural(np.random.default_rng(1221), 8_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8)
X, q = X[m], {k: v[m] for k, v in q.items()}
h = np.zeros((len(X), 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
hW = h @ W.T
sv = np.maximum(q["Sv"], 0); width = q["S"] - sv
names_new = lambda x: np.argmax(np.maximum(x[:, None] * w + hW, 0) @ U.T, 1) == 9   # noqa: E731
lo, hi = sv - width, q["S"] + 0.5 * (q["M"] - q["S"])
ok = ~names_new(lo) & names_new(hi)
for _ in range(40):
    mid = (lo + hi) / 2
    nn = names_new(mid)
    hi = np.where(nn, mid, hi); lo = np.where(nn, lo, mid)
h, hW, q, sv, xs = h[ok], hW[ok], {k: v[ok] for k, v in q.items()}, sv[ok], hi[ok]
n = len(h)
pre = xs[:, None] * w + hW
D = pre > 0
s = np.maximum(pre, 0) @ U.T
s[:, 9] = -np.inf
j = np.argmax(s, 1)
vD = (U[9][None, :] - U[j]) * D
g = -(vD @ W) / (vD @ w)[:, None]
Ho = h[:, ORD]
contrib = {}
for name in NAMES:
    p = np.zeros((n, 16))
    p[:, ORD] = (2 if IS_COMPLEX[name] else 1) * np.real(np.multiply.outer(Ho @ LEFT[name], RIGHT[name]))
    contrib[name] = (g * p).sum(1)
for k in (4, 5, 9):
    contrib[f"neuron {k}"] = g[:, k] * h[:, k]
part = {gname: sum(contrib[x] for x in members) for gname, members in GROUPS.items()}
assert np.abs(sum(part.values()) - xs).max() < 1e-6
A = np.column_stack([q["M"], q["S"], sv])
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]; a_new = np.minimum(q["aM"], q["aS"])
pid = (D @ (1 << np.arange(16))) * 16 + j
out = [f"main-case states at t <= 8, S_t > 0, with a crossing: {n:,} (seed 1221).  Groups: kind, e, a_new, on/off pattern at x*,"
       " best other entry; groups with >= 400 states.", "Weighted mean coefficients on (M_t, S_t, S_prev+) of each part's contribution"
       " to x*; sd = weighted spread over groups of the coefficient on S_prev+.", ""]
for kind, ksel in (("new runner-up", nru), ("overtaking", ~nru)):
    for ee in range(1, 7):
        sel = ksel & (e == ee)
        rows, wts = [], []
        for an in np.unique(a_new[sel]):
            s2 = sel & (a_new == an)
            ids, cnt = np.unique(pid[s2], return_counts=True)
            for pk in ids[cnt >= 400]:
                k = s2 & (pid == pk)
                co = {nm: np.linalg.lstsq(A[k], y[k], rcond=None)[0] for nm, y in part.items()}
                co["x*"] = np.linalg.lstsq(A[k], xs[k], rcond=None)[0]
                rows.append(co); wts.append(k.sum())
        if not rows:
            continue
        wv = np.array(wts) / sum(wts)
        out.append(f"-- {kind}, e = {ee}: {len(rows)} groups covering {sum(wts) / sel.sum():.0%} of {sel.sum():,} states")
        for nm in list(part) + ["x*"]:
            c = np.array([r[nm] for r in rows])
            mean = wv @ c
            sd = np.sqrt(wv @ (c[:, 2] - mean[2]) ** 2)
            out.append(f"   {nm:>7}: " + " ".join(f"{x:+.2f}" for x in mean) + f"   sd on S_prev+ {sd:.2f}")
        out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "comparison_value_patterns.txt").write_text(txt + "\n", encoding="utf-8")
