"""W25 (Runner, 2026-12-13): why does so little of S_prev reach the comparison value x*?

At x* the new input's score (entry 9) equals the best other entry j's score (the runner-up S_t in 97% of states), so
    d x*/d S_prev = -[ U[9] D W dh  -  U[j] D W dh ] / (v D w),   dh = d h_t / d S_prev,  v = U[9] - U[j],
exactly while no neuron flips.  Split into the part through the new input's score and the part through the runner-up's:
    through entry 9 = -U[9] D W dh / (v D w),   through entry j = +U[j] D W dh / (v D w),   sum = d x*/d S_prev.
Two readings, written before running:
  (a) each part is near 0: neither score depends on S_prev;
  (b) each part is large and they cancel: S_prev shifts both scores alike (a common offset), and only their difference
      is free of it.
Guess: (b).  Main case, t <= 8, S_t > 0, S_prev > 0; finite difference 1e-4 in the value of the input that is S_prev.
Output: sprev_two_scores.txt.   Run: python -B sprev_two_scores.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2] / "mechanistic-report" / "hide")]
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from common import U, W, w                                         # noqa: E402

EPS = 1e-4
X, t = natural(np.random.default_rng(1225), 4_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8) & (q["Sv"] > 0)
X, q = X[m], {k: v[m] for k, v in q.items()}
r = np.arange(len(X))
ce = 9 - np.minimum(q["aM"], q["aS"])
pos = np.argsort(np.where(np.arange(10)[None, :] < ce[:, None], X, -np.inf), 1)[:, -2]
assert np.allclose(X[r, pos], q["Sv"])


def forward(X):
    h = np.zeros((len(X), 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    return h


h = forward(X)
hW = h @ W.T
sv = q["Sv"]
names_new = lambda x: np.argmax(np.maximum(x[:, None] * w + hW, 0) @ U.T, 1) == 9   # noqa: E731
lo, hi = sv - (q["S"] - sv), q["S"] + 0.5 * (q["M"] - q["S"])
ok = ~names_new(lo) & names_new(hi)
for _ in range(46):
    mid = (lo + hi) / 2
    nn = names_new(mid)
    hi = np.where(nn, mid, hi); lo = np.where(nn, lo, mid)
xs = hi
pre = xs[:, None] * w + hW
D = pre > 0
s = np.maximum(pre, 0) @ U.T; s[:, 9] = -np.inf
j = np.argmax(s, 1)
X1 = X.copy(); X1[r, pos] += EPS
dh = (forward(X1) - h) / EPS
den = ((U[9][None, :] - U[j]) * D) @ w
via9 = -(((U[9][None, :] * D) @ W) * dh).sum(1) / den
viaj = +(((U[j] * D) @ W) * dh).sum(1) / den
tot = via9 + viaj
keep = ok & (9 - j == q["aS"] + 1)                                  # best other entry is the runner-up
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
out = [f"main case, t <= 8, S_t > 0, S_prev > 0: {len(X):,} states (seed 1225); with a crossing and the runner-up as the best other entry: "
       f"{keep.mean():.1%}", "mean d x*/d S_prev and its two parts, e = 1..6; last line: mean |through entry 9| for scale", ""]
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    out.append(f"== {kind}: states per e " + " ".join(f"{(keep & sel & (e == k)).sum():6d}" for k in range(1, 7)))
    for lab, v in (("through the new input's score", via9), ("through the runner-up's score", viaj), ("total", tot),
                   ("|through the new input's score|", np.abs(via9))):
        out.append(f"   {lab:32s}" + " ".join(f"{v[keep & sel & (e == k)].mean():+7.3f}" for k in range(1, 7)))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "sprev_two_scores.txt").write_text(txt + "\n", encoding="utf-8")
