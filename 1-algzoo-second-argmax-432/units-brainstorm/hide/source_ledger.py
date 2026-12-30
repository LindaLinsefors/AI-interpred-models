"""Runner, 2026-12-30 (units brainstorm). The state as a sum of launched patterns.

Exact identity for the 13 non-pulse neurons N, with A = W[N, N], c_s[n] = max(0, -pre-activation) the clipped amount:
    h_t[N] = sum_{s <= t} A^(t-s) ( w[N] x_s  +  sum_{p in 4,5,9} W[N, p] h_(s-1)[p]  +  c_s[N] )
So every source (an input, a firing of a pulse neuron, a clipped neuron) launches a pattern that is fixed up to its size
and depends only on the time since. No approximation; the non-linearity is only in the sizes of the sources.

Question: how do the modes split over sources, and do the sources cancel heavily (which would make them bad units)?
For each mode at t = 9: rms of each source's part / rms of the mode coordinate, and the cancellation factor
(sum of the parts' rms) / rms of the coordinate.
Guess before running: level is mostly neuron 4; runner gets sizeable parts from 4, 5 and comparators 7, 8, cancelling.
Output: source_ledger.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, W, sample, w                              # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES                          # noqa: E402

N = 200_000
X = sample(N, seed=1230)
o = np.array(ORD); A = W[np.ix_(o, o)]
SRC = ["input", "n4", "n5", "n9", "c1", "c6", "c7", "c8", "wave"]
parts = {s: np.zeros((N, 13)) for s in SRC}
h = np.zeros((N, 16))
fired = np.zeros(16)
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    clip = np.maximum(-pre, 0)[:, o]
    fired += (pre > 0).mean(0)
    new = {"input": X[:, t, None] * w[o], "n4": h[:, 4, None] * W[o, 4], "n5": h[:, 5, None] * W[o, 5],
           "n9": h[:, 9, None] * W[o, 9]}
    for n in (1, 6, 7, 8):
        new[f"c{n}"] = clip * (o == n)
    new["wave"] = clip * ~np.isin(o, [1, 6, 7, 8])
    for s in SRC:
        parts[s] = parts[s] @ A.T + new[s]
    h = np.maximum(pre, 0)
assert np.allclose(sum(parts.values()), h[:, o], atol=1e-6)

rms = lambda z: np.sqrt(np.mean(np.abs(z) ** 2))
out = ["200,000 N(0,1) sequences, t = 9. Identity checked to 1e-6.",
       "rms of each source's part of a mode coordinate / rms of that coordinate; last column = sum of the row (cancellation)",
       "mode      " + " ".join(f"{s:>6s}" for s in SRC) + "    sum"]
for k in NAMES:
    z = rms(h[:, o] @ LEFT[k])
    r = [rms(parts[s] @ LEFT[k]) / z for s in SRC]
    out.append(f"{k:9s} " + " ".join(f"{v:6.2f}" for v in r) + f" {sum(r):6.2f}")

# Is the maximum the running sum of neuron 4's firings?  (h_9[4] has not reached the 13 neurons yet)
M, M8 = np.maximum(X.max(1), 0), np.maximum(X[:, :9].max(1), 0)
h = np.zeros((N, 16)); tot = np.zeros(N)
for t in range(9):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0); tot += h[:, 4]
tot /= w[4]
r2 = lambda y, yh: 1 - np.mean((y - yh) ** 2) / y.var()
b = (tot @ M8) / (tot @ tot)
out += ["", f"sum over s <= 8 of h_s[4] / w_4 against the maximum of x_0..x_8 (positive part): R2 as is {r2(M8, tot):.3f}, "
        f"with one factor {b:.3f}: {r2(M8, b * tot):.3f}"]
lv = h_level = None
hh = sum(parts.values()) @ LEFT["level"] / w[4]
b1, b2 = (hh @ M8) / (hh @ hh), None
out.append(f"level coordinate / w_4 against the same maximum, one factor {b1:.3f}: R2 {r2(M8, b1 * hh):.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "source_ledger.txt").write_text(txt + "\n", encoding="utf-8")
