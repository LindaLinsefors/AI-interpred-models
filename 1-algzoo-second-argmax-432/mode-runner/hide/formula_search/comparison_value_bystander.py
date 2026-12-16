"""W23a (Runner, 2026-12-13; Juniper's cheap first look): is the runner/tape pairing in the comparison value specific to
S_prev, an input the runner coordinate still holds?

As in v_juniper/comparison_value_sprev_by_neuron.py: d x* / d v = g . (d h_t / d v) by finite difference of the forward
pass, for v = the value of (i) S_prev and (ii) a bystander: the third-largest input before the event (below S_prev,
older than the event), only where it is positive.  Split by part of h_t: runner, tape (4 modes), the rest.
Predictions written before running: for S_prev, runner + and tape - of similar size (Juniper's numbers).  For the
bystander, either (a) runner and tape shares each near 0 (|.| < 0.05): the pairing is specific to an input the runner
coordinate holds; or (b) they are again large and opposite: the cancellation is generic, for any old input.
Output: comparison_value_bystander.txt.   Run: python -B comparison_value_bystander.py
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
X, t = natural(np.random.default_rng(1223), 6_000_000)
q = F.quantities(X, t)
ce = 9 - np.minimum(q["aM"], q["aS"])                     # column of the event
Xb = np.where(np.arange(10)[None, :] < ce[:, None], X, -np.inf)
order = np.argsort(Xb, 1)
pos_sv, pos_b = order[:, -2], order[:, -3]
r = np.arange(len(X))
vb = Xb[r, pos_b]
m = F.mask(q, "main") & (t <= 8) & (q["Sv"] > 0) & np.isfinite(vb) & (vb > 0)
X, q, pos_sv, pos_b = X[m], {k: v[m] for k, v in q.items()}, pos_sv[m], pos_b[m]
r = np.arange(len(X))
assert np.allclose(X[r, pos_sv], q["Sv"])


def forward(X):
    h = np.zeros((len(X), 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    return h


def crossing(h, lo, hi):
    hW = h @ W.T
    names_new = lambda x: np.argmax(np.maximum(x[:, None] * w + hW, 0) @ U.T, 1) == 9   # noqa: E731
    ok = ~names_new(lo) & names_new(hi)
    lo, hi = lo.copy(), hi.copy()
    for _ in range(46):
        mid = (lo + hi) / 2
        nn = names_new(mid)
        hi = np.where(nn, mid, hi); lo = np.where(nn, lo, mid)
    return hi, ok, hW


h = forward(X)
sv = q["Sv"]; lo0, hi0 = sv - (q["S"] - sv), q["S"] + 0.5 * (q["M"] - q["S"])
xs, ok, hW = crossing(h, lo0, hi0)
pre = xs[:, None] * w + hW
D = pre > 0
s = np.maximum(pre, 0) @ U.T; s[:, 9] = -np.inf
j = np.argmax(s, 1)
vD = (U[9][None, :] - U[j]) * D
g = -(vD @ W) / (vD @ w)[:, None]
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
out = [f"main-case states, t <= 8, S_t > 0, S_prev > 0, a positive third input before the event: {len(X):,} (seed 1223)",
       "mean d x*/d v and its split by part, e = 1..6 (states where g . dh agrees with the redone bisection within 0.02)", ""]
for vname, pos in (("S_prev", pos_sv), ("bystander (third largest before the event)", pos_b)):
    X1 = X.copy(); X1[r, pos] += EPS
    h1 = forward(X1)
    xs1, ok1, _ = crossing(h1, lo0, hi0)
    dh = (h1 - h) / EPS
    direct = (xs1 - xs) / EPS
    keep = ok & ok1 & (np.abs(direct - (g * dh).sum(1)) < 0.02)
    sh = {}
    for name in NAMES:
        z = dh[:, ORD] @ LEFT[name]
        sh[name] = (g[:, ORD] * ((2 if IS_COMPLEX[name] else 1) * np.real(np.multiply.outer(z, RIGHT[name])))).sum(1)
    parts = {"runner": sh["runner"], "tape (4 modes)": sh["h2"] + sh["alt"] + sh["h3"] + sh["short"],
             "everything else": direct - sh["runner"] - sh["h2"] - sh["alt"] - sh["h3"] - sh["short"], "x* itself": direct,
             "|dh_t| summed over neurons": np.abs(dh).sum(1)}
    out.append(f"== v = {vname}")
    for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
        out.append(f"   {kind}: states per e " + " ".join(f"{(keep & sel & (e == k)).sum():6d}" for k in range(1, 7)))
        for pn, val in parts.items():
            out.append(f"      {pn:28s}" + " ".join(f"{val[keep & sel & (e == k)].mean():+7.3f}" for k in range(1, 7)))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "comparison_value_bystander.txt").write_text(txt + "\n", encoding="utf-8")
