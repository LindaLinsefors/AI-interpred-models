"""W23b (Runner, 2026-12-13; Juniper's full check): does the event erase S_prev from the comparison mode by mode, or only
in total?

S_prev arrived before the event, so its whole effect on the comparison value x* passes through the state just before the
event, h_(te-1).  Its footprint there, c = d h_(te-1) / d S_prev (finite difference), splits exactly into mode parts c_k
(nine modes + pulse neurons).  For each part:
  before_k = g_before . c_k   g_before = readout of the comparison value at te-1 (x* for the next input, then; it should
                              give about 1 in total: before the event S_prev is the runner-up)
  after_k  = G . c_k          G = readout of x* at t carried back to h_(te-1) through the steps in between (finite
                              difference of the forward pass from h_(te-1) + eps c_k; exact while no neuron flips)
Sum of after_k = d x*/d S_prev (checked).  Juniper's two outcomes:
  (A) after_k near 0 for every mode in which c is large: the event erases S_prev whatever its footprint;
  (B) after_k large for runner and tape and only the sum near 0: it rests on how the state stored S_prev.
Juniper's guess, written before running: (B).
Output: comparison_value_through_event.txt.   Run: python -B comparison_value_through_event.py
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

ORD = np.array(ORD); EPS = 1e-4
GROUPS = {"runner": ["runner"], "level": ["level"], "clock": ["clock"], "tape (4 modes)": ["h2", "alt", "h3", "short"],
          "fast (trans, echo)": ["trans", "echo"], "pulse neurons": ["pulses"]}
X, t = natural(np.random.default_rng(1224), 4_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8) & (q["Sv"] > 0)
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X); r = np.arange(n)
ce = 9 - np.minimum(q["aM"], q["aS"])
Xb = np.where(np.arange(10)[None, :] < ce[:, None], X, -np.inf)
pos = np.argsort(Xb, 1)[:, -2]
assert np.allclose(X[r, pos], q["Sv"])
nru = q["aS"] < q["aM"]; e = np.abs(q["aM"] - q["aS"])
Mold = np.where(nru, q["M"], q["S"]); sv = q["Sv"]


def run(X, h0, c_from, c_to):
    """steps c_from[i] .. c_to (inclusive), starting from h0; columns outside the range leave h unchanged."""
    h = h0.copy()
    for c in range(10):
        act = ((c >= c_from) & (c <= c_to))[:, None]
        h = np.where(act, np.maximum(X[:, c, None] * w + h @ W.T, 0), h)
    return h


def readout(h, lo, hi):
    hW = h @ W.T
    names_new = lambda x: np.argmax(np.maximum(x[:, None] * w + hW, 0) @ U.T, 1) == 9   # noqa: E731
    ok = ~names_new(lo) & names_new(hi)
    lo, hi = lo.copy(), hi.copy()
    for _ in range(46):
        mid = (lo + hi) / 2
        nn = names_new(mid)
        hi = np.where(nn, mid, hi); lo = np.where(nn, lo, mid)
    pre = hi[:, None] * w + hW
    s = np.maximum(pre, 0) @ U.T; s[:, 9] = -np.inf
    vD = (U[9][None, :] - U[np.argmax(s, 1)]) * (pre > 0)
    return hi, ok, -(vD @ W) / (vD @ w)[:, None]


zero = np.zeros((n, 16))
end_before = ce - 1
hp = run(X, zero, np.zeros(n, int), end_before)                      # h_(te-1)
X1 = X.copy(); X1[r, pos] += EPS
c = (run(X1, zero, np.zeros(n, int), end_before) - hp) / EPS        # footprint of S_prev before the event
ht = run(X, hp, ce, 9)
xs, ok_t, g = readout(ht, sv - (q["S"] - sv), q["S"] + 0.5 * (q["M"] - q["S"]))
xb, ok_b, g_b = readout(hp, sv - 0.5 * (Mold - sv), sv + 0.5 * (Mold - sv))
parts = {}
co = c[:, ORD]
for name in NAMES:
    p = np.zeros((n, 16))
    p[:, ORD] = (2 if IS_COMPLEX[name] else 1) * np.real(np.multiply.outer(co @ LEFT[name], RIGHT[name]))
    parts[name] = p
pp = np.zeros((n, 16)); pp[:, [4, 5, 9]] = c[:, [4, 5, 9]]; parts["pulses"] = pp
assert np.abs(sum(parts.values()) - c).max() < 1e-6
after, before = {}, {}
for name, p in parts.items():
    dht = (run(X, hp + EPS * p, ce, 9) - ht) / EPS
    after[name] = (g * dht).sum(1)
    before[name] = (g_b * p).sum(1)
dht_all = (run(X, hp + EPS * c, ce, 9) - ht) / EPS
tot_after = (g * dht_all).sum(1)
lin_ok = np.abs(sum(after.values()) - tot_after) < 0.02            # no flips under the separate perturbations
keep = ok_t & ok_b & lin_ok
out = [f"main-case states, t <= 8, S_t > 0, S_prev > 0: {n:,} (seed 1224); with both readouts and linear: {keep.mean():.1%}",
       f"check: before the event the comparison value x*_before is S_prev within 10% of (M_old - S_prev) in "
       f"{(np.abs(xb - sv) < 0.1 * (Mold - sv))[keep].mean():.1%} of states",
       "contribution of each mode part of S_prev's footprint (before the event) to the comparison value; means, e = 1..6", ""]
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    out.append(f"== {kind}: states per e " + " ".join(f"{(keep & sel & (e == k)).sum():6d}" for k in range(1, 7)))
    for lab, d in (("before the event (g_before . c_k)", before), ("after, at step t (G . c_k)", after)):
        out.append(f"   {lab}")
        for gname, members in GROUPS.items():
            v = sum(d[x] for x in members)
            out.append(f"      {gname:22s}" + " ".join(f"{v[keep & sel & (e == k)].mean():+7.3f}" for k in range(1, 7)))
        v = sum(d.values())
        out.append(f"      {'total':22s}" + " ".join(f"{v[keep & sel & (e == k)].mean():+7.3f}" for k in range(1, 7)))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "comparison_value_through_event.txt").write_text(txt + "\n", encoding="utf-8")
