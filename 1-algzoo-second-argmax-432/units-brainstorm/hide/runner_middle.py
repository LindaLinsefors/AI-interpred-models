"""Runner, 2026-12-30 (units brainstorm, round 2). Answer to Lyra's middle test (lyra_second_pass.md): who wins instead?

Prefix of 9 inputs, maximum M at i, runner-up S at j, both at least 2 old, S > 0.  Edit the state, then append x = (M+S)/2.
Reading by slices: heights between S and M hold ONE mark, at i.  'Move the lone mark from i to j' = h + (M-S)(p_j - p_i)
(Lyra's eq. 2, exact in the slice picture).  Taking the donor's clock also imports the donor's clock share of the lower
slices and of the conflicts (the tie-break), which belong to the other order of the two inputs.
Predicted before running: (a) where the donor clock fails, the network names j, not i; (b) the donor's clock minus the moved
lone mark's clock carries the damage: adding only that difference to the good edit spoils the middle as much; (c) that
difference pushes the margin new - j down by several M at once.
Output: runner_middle.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                                          # noqa: E402
from modes import LEFT, RIGHT                                            # noqa: E402

o = np.array(ORD)
rng = np.random.default_rng(3031)
x = rng.normal(size=(100_000, 9)); j, i = x.argsort(1)[:, -2:].T
ok = (x[np.arange(len(x)), j] > 0) & (i <= 6) & (j <= 6)
x, i, j = x[ok], i[ok], j[ok]; r = np.arange(len(x)); M, S = x[r, i, None], x[r, j, None]
y = x.copy(); y[r, i], y[r, j] = S[:, 0], M[:, 0]


def state(X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


CLK = np.zeros((16, 16)); CLK[np.ix_(o, o)] = 2 * np.real(np.outer(RIGHT["clock"], LEFT["clock"]))
h, b = state(x), state(y); p = state(np.eye(9))
lone = (M - S) * (p[j] - p[i])
dclk = (b - h) @ CLK.T; extra = dclk - lone @ CLK.T
out = [f"{len(x):,} prefixes, seed 3031", "then x = (M + S)/2:   names new | j | i | other    margin new - j (units of M): mean, sd;   j now and after 1.25 M"]
nxt = lambda v, z: np.maximum(z * w + v @ W.T, 0) @ U.T
for lab, v in (("no edit", h), ("donor's clock", h + dclk), ("lone mark moved from i to j", h + lone), ("lone mark moved + (donor's clock - its clock)", h + lone + extra),
               ("no edit + (donor's clock - lone mark's clock)", h + extra), ("true exchange of the two inputs", b)):
    s = nxt(v, (M + S) / 2); a = s.argmax(1); mg = (s[:, 9] - s[r, j]) / M[:, 0]
    hi = nxt(v, 1.25 * M).argmax(1) == j; now = (v @ U.T).argmax(1) == j + 1
    out.append(f"   {lab:48s} {np.mean(a == 9):.3f} | {np.mean(a == j):.3f} | {np.mean(a == i):.3f} | {np.mean((a != 9) & (a != j) & (a != i)):.3f}    {mg.mean():+6.1f} {mg.std():5.1f}    {np.mean(now & hi):.3f}")
ex = (extra[:, o] @ LEFT["clock"]) / M[:, 0] / w[4]
out += ["", f"size of the extra clock |z| / (w4 M): mean {np.abs(ex).mean():.3f}; of the lone mark's move {np.abs(((lone[:, o]) @ LEFT['clock']) / M[:, 0] / w[4]).mean():.3f}"]
came = j > i
for lab, k in (("runner-up came second", came), ("runner-up was overtaken", ~came)):
    s = nxt(h + dclk, (M + S) / 2); a = s.argmax(1); s2 = nxt(h + lone, (M + S) / 2).argmax(1)
    out.append(f"   {lab}: donor's clock names new {np.mean((a == 9)[k]):.3f}, j {np.mean((a == j)[k]):.3f}; lone mark moved: new {np.mean((s2 == 9)[k]):.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_middle.txt").write_text(txt + "\n", encoding="utf-8")
