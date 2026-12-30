"""Runner, 2026-12-30 (units brainstorm, round 3). Which conflicts make the tie-break, by neuron and step?  Two-input histories.

History: 1, zeros, s at distance d, zeros.  Two heights only: lone (above the smaller) and both.  Exact ledger as in
runner_heights3.py: real state minus the sum of the two slices = sum over (neuron, step) of conflicts, carried on by the real
on/off doors.  Margin (larger - smaller) read k = 3 steps after the second input, in units of the larger input, averaged over
s / larger in (0.1 .. 0.95), i.e. the size of the tie-break.  For each d: slices, conflicts at the comparators at the event, and
every other (neuron, step after the event) that contributes more than 1.
Output: runner_tiebreak2.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

Us = U[::-1]; C = (1, 6, 7, 8); k = 3
r = np.linspace(0.05, 0.95, 19)
out = [f"margin (larger - smaller) {k} steps after the second input, units of the larger input, mean over smaller/larger = 0.05..0.95"]
tab = {}
for kind in ("second input smaller", "second input larger"):
    out.append(f"{kind}:   d | network | slices | comparators at the event | other conflicts, neuron@step after the event")
    for d in range(1, 7):
        x1, x2 = (np.ones_like(r), r) if kind.endswith("smaller") else (r, np.ones_like(r))
        X = np.zeros((len(r), d + 1 + k)); X[:, 0], X[:, d] = x1, x2
        lo = np.minimum(x1, x2); hi = 1.0
        both = np.zeros(d + 1 + k); both[[0, d]] = 1
        top = np.zeros(d + 1 + k); top[0 if kind.endswith("smaller") else d] = 1
        h = np.zeros((len(r), 16)); hb = np.zeros(16); ht = np.zeros(16); src = {}
        for t in range(d + 1 + k):
            pre = X[:, [t]] * w + h @ W.T; pb, pt = both[t] * w + W @ hb, top[t] * w + W @ ht
            D = pre > 0
            for q in src:
                src[q] = (src[q] @ W.T) * D
            dl = lo[:, None] * (D * 1.0 - (pb > 0)) * pb + (hi - lo)[:, None] * (D * 1.0 - (pt > 0)) * pt
            for n in range(16):
                if np.abs(dl[:, n]).max() > 1e-12:
                    e = np.zeros((len(r), 16)); e[:, n] = dl[:, n]; src[(n, t - d)] = e
            h, hb, ht = np.maximum(pre, 0), np.maximum(pb, 0), np.maximum(pt, 0)
        sl = lo[:, None] * hb + (hi - lo)[:, None] * ht
        assert np.allclose(sl + sum(src.values()), h, atol=1e-8)
        a_big, a_small = (d + k, k) if kind.endswith("smaller") else (k, d + k)
        g = Us[a_big] - Us[a_small]; m = lambda A: (A @ g).mean()
        comp = sum(m(v) for (n, s), v in src.items() if n in C and s == 0)
        rest = sorted(((m(v), n, s) for (n, s), v in src.items() if not (n in C and s == 0)), key=lambda z: -abs(z[0]))
        out.append(f"                          {d} | {m(h):+6.1f}  | {m(sl):+5.1f}  |        {comp:+6.1f}            | " + "  ".join(f"{n}@{s}: {v:+.1f}" for v, n, s in rest if abs(v) > 1))
txt = "\n".join(out); print(txt); (HERE / "runner_tiebreak2.txt").write_text(txt + "\n", encoding="utf-8")
