"""Runner, 2026-12-30 (units brainstorm). Ledger: who put the marks on the cells of real states?

Exact: h_t[N] = sum over sources of A^(steps since) * pattern * amount.  In slot coordinates each source's part shifts
along.  For natural final states (S > 0, maximum and runner-up at least 2 old) the content of the runner-up's cell, the
maximum's cell and an average other cell, split by source:
   n5 = neuron 5's pulse for that very input / for other inputs, n4 likewise, n9, comparators (all four), clipped wave
   neurons, inputs directly.
The runner-up is split into "came second" and "was overtaken".
Output: runner_slots6.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, SLOT, W, o, w                               # noqa: E402
from common import sample                                                # noqa: E402

N = 300_000
X = sample(N, seed=1232); R = np.arange(N)
h = np.zeros((N, 16))
C = np.isin(o, [1, 6, 7, 8])
SRC = ["n5", "n4", "n9", "comp", "wave", "input"]
part = {s: np.zeros((N, 13)) for s in SRC}
# own marks: slot contents contributed to the cell of the input that caused the pulse
own5 = np.zeros((N, 10)); own4 = np.zeros((N, 10))                        # by input index, amount of the pulse
M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1)
ever_max = np.zeros((N, 10), bool)
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    clip = np.maximum(-pre, 0)[:, o]
    new = {"n5": h[:, [5]] * W[o, 5], "n4": h[:, [4]] * W[o, 4], "n9": h[:, [9]] * W[o, 9], "comp": clip * C, "wave": clip * ~C,
           "input": X[:, t, None] * w[o]}
    # the input's direct pattern and the part of the comparators' clip that only cancels it belong together
    for s in SRC:
        part[s] = part[s] @ A.T + new[s]
    h = np.maximum(pre, 0)
    if t >= 1:
        own5[:, t - 1] = h[:, 5]
    own4[:, t] = h[:, 4]
    x = X[:, t]
    newM = x > M; newS = ~newM & (x > S)
    S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, t, pS))
    M = np.where(newM, x, M); pM = np.where(newM, t, pM)
    ever_max[:, t] = newM
assert np.allclose(sum(part.values()), h[:, o], atol=1e-6)
cells = {s: v @ SLOT.T for s, v in part.items()}                          # (N, 8)
cells["comp + input"] = cells.pop("comp") + cells.pop("input")
A4 = SLOT @ A @ W[o, 4]                                                   # neuron 4's pattern when its input is 2 old
quiet = (S > 0) & (9 - pM >= 2) & (9 - pS >= 2)
was = quiet & ever_max[R, pS]; came = quiet & ~ever_max[R, pS]
out = [f"{N:,} sequences; quiet final states: {quiet.sum():,} (came second {came.sum():,}, was overtaken {was.sum():,})",
       "content of a cell in units of M: mean (sd) by source; 'own' = pulse caused by the very input the cell belongs to", ""]
hdr = ["own n5", "own n4", "other n5", "other n4", "n9", "comp + input", "wave", "all"]
out.append(f"{'cell':34s}" + "".join(f"{x:>15s}" for x in hdr))
tot = sum(cells.values())


def line(lab, k, p):
    a = 9 - p
    ow5 = own5[R, p]; ow4 = own4[R, p] * A4[0] * 1.0
    vals = {"own n5": ow5, "own n4": ow4, "other n5": cells["n5"][R, np.clip(a - 2, 0, 7)] - ow5,
            "other n4": cells["n4"][R, np.clip(a - 2, 0, 7)] - ow4, "n9": cells["n9"][R, np.clip(a - 2, 0, 7)],
            "comp + input": cells["comp + input"][R, np.clip(a - 2, 0, 7)], "wave": cells["wave"][R, np.clip(a - 2, 0, 7)],
            "all": tot[R, np.clip(a - 2, 0, 7)]}
    out.append(f"{lab:34s}" + "".join(f"{(v[k] / M[k]).mean():+8.1f} ({(v[k] / M[k]).std():4.1f})" for v in vals.values()))


line("runner-up, came second", came, pS)
line("runner-up, was overtaken", was, pS)
line("maximum", quiet, pM)
line("maximum (runner-up came second)", came, pM)
line("maximum (runner-up was overtaken)", was, pM)
rng = np.random.default_rng(0)
q = rng.integers(0, 8, N)
other = quiet & (q != pM) & (q != pS) & (X[R, q] < 0.3 * S)
line("random small input (< 0.3 S)", other, q)
out += ["", "difference runner-up cell minus maximum cell, by source, came second / was overtaken"]
for lab, k in (("came second", came), ("was overtaken", was)):
    a, b = 9 - pS - 2, 9 - pM - 2
    vals = []
    for s in ("n5", "n4", "n9", "comp + input", "wave"):
        d = (cells[s][R, np.clip(a, 0, 7)] - cells[s][R, np.clip(b, 0, 7)])[k] / M[k]
        vals.append(f"{s} {d.mean():+.1f} ({d.std():.1f})")
    d = (tot[R, np.clip(a, 0, 7)] - tot[R, np.clip(b, 0, 7)])[k] / M[k]
    out.append(f"  {lab:14s} " + ";  ".join(vals) + f";  all {d.mean():+.1f} ({d.std():.1f})")
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots6.txt").write_text(txt + "\n", encoding="utf-8")
