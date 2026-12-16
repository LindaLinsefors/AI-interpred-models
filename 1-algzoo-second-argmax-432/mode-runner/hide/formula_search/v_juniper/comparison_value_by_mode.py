"""Juniper, 2026-12-11: the network's comparison value x*, split exactly by mode.

x* = the smallest next input at which the answer names the new input (comparison_value.py).  At x* the new input's
score equals the score of the best other entry j:  v . D (x* w + W h_t) = 0,  v = U[9] - U[j],  D = which neurons
are on at x*.  So, per state,
    x* = g . h_t,    g = -(v D W) / (v D w),
linear in the state h_t.  h_t is the sum of nine mode parts (on the 13 non-pulse neurons) and the three pulse
neurons, so x* = sum over parts of g . (part): an exact split, checked below.  Each part's contribution is then
regressed on (M_t, S_t, S_prev+) per kind of event and e.  The columns of one block add up to the fit of x* itself.
Output: comparison_value_by_mode.txt.   Run: python -B comparison_value_by_mode.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent)); sys.path.insert(0, str(FS.parents[2] / "mechanistic-report" / "hide"))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from common import ORD, U, W, w                                    # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT                   # noqa: E402

ORD = np.array(ORD)
X, t = natural(np.random.default_rng(1215), 4_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8)
X, q = X[m], {k: v[m] for k, v in q.items()}
h = np.zeros((len(X), 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
hW = h @ W.T
sv = np.maximum(q["Sv"], 0); width = q["S"] - sv
scores = lambda x: np.maximum(x[:, None] * w + hW, 0) @ U.T
names_new = lambda x: np.argmax(scores(x), 1) == 9
lo, hi = sv - width, q["S"] + 0.5 * (q["M"] - q["S"])
ok = ~names_new(lo) & names_new(hi)
for _ in range(40):
    mid = (lo + hi) / 2
    nn = names_new(mid)
    hi = np.where(nn, mid, hi); lo = np.where(nn, lo, mid)
h, hW, q, sv, xs = h[ok], hW[ok], {k: v[ok] for k, v in q.items()}, sv[ok], hi[ok]
n = len(h); r = np.arange(n)
pre = xs[:, None] * w + hW
D = pre > 0
s = np.maximum(pre, 0) @ U.T
s[:, 9] = -np.inf
j = np.argmax(s, 1)
v = U[9][None, :] - U[j]
vD = v * D
g = -(vD @ W) / (vD @ w)[:, None]
out = [f"main-case states at t <= 8, S_t > 0, with a crossing: {n:,}.  Check: median |g . h - x*| = {np.median(np.abs((g * h).sum(1) - xs)):.1e},"
       f" 99th percentile {np.quantile(np.abs((g * h).sum(1) - xs), 0.99):.1e}",
       f"the best other entry at x* is the runner-up S_t in {(9 - j == q['aS'] + 1).mean():.3f} of states, the maximum in {(9 - j == q['aM'] + 1).mean():.3f}", ""]
Ho = h[:, ORD]
parts = {}
for name in NAMES:
    z = Ho @ LEFT[name]
    p = np.zeros((n, 16))
    p[:, ORD] = (2 if IS_COMPLEX[name] else 1) * np.real(np.multiply.outer(z, RIGHT[name]))
    parts[name] = p
for k in (4, 5, 9):
    p = np.zeros((n, 16)); p[:, k] = h[:, k]; parts[f"neuron {k}"] = p
out.append(f"check: largest |sum of parts - h| = {np.abs(sum(parts.values()) - h).max():.1e}")
contrib = {name: (g * p).sum(1) for name, p in parts.items()}
A = np.column_stack([q["M"], q["S"], sv])
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
groups = [("e = 1", e == 1), ("e = 2-3", (e >= 2) & (e <= 3)), ("e = 4", e == 4), ("e = 5", e == 5), ("e = 6", e == 6)]
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    for lab, eg in groups:
        k = sel & eg
        co = {name: np.linalg.lstsq(A[k], c[k], rcond=None)[0] for name, c in contrib.items()}
        tot = np.linalg.lstsq(A[k], xs[k], rcond=None)[0]
        out += ["", f"-- {kind}, {lab} ({k.sum():,} states): contribution to x*, coefficients on M_t, S_t, S_prev+   (x* itself: "
                + " ".join(f"{c:+.2f}" for c in tot) + ")"]
        for name, c in co.items():
            if np.abs(c).max() >= 0.005:
                out.append(f"   {name:>9}: " + " ".join(f"{x:+.2f}" for x in c))
# Within one on/off pattern D and one entry j the readout g is the same vector for every state.  Does the split look
# the same inside the most common pattern of a group?  (Selection: which states have that pattern depends on the values.)
pid = (D @ (1 << np.arange(16))) * 16 + j
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    for lab, eg in (("e = 2-3", (e >= 2) & (e <= 3)), ("e = 5", e == 5)):
        k0 = sel & eg & (np.minimum(q["aM"], q["aS"]) == 2) & (e == (2 if lab == "e = 2-3" else 5))   # one age cell
        ids, cnt = np.unique(pid[k0], return_counts=True)
        k = k0 & (pid == ids[np.argmax(cnt)])
        tot = np.linalg.lstsq(A[k], xs[k], rcond=None)[0]
        out += ["", f"-- {kind}, {lab}, a_new = 2, most common pattern only ({k.sum():,} of {k0.sum():,} states; {len(ids)} patterns in the group):"
                " coefficients on M_t, S_t, S_prev+   (x* itself: " + " ".join(f"{c:+.2f}" for c in tot) + ")"]
        for name, c in contrib.items():
            co = np.linalg.lstsq(A[k], c[k], rcond=None)[0]
            if np.abs(co).max() >= 0.005:
                out.append(f"   {name:>9}: " + " ".join(f"{x:+.2f}" for x in co))
(HERE / "comparison_value_by_mode.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
