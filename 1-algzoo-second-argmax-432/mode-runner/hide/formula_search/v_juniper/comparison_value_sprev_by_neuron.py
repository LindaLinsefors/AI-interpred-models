"""Juniper, 2026-12-12.  Why does the tape cancel the runner mode's share of S_prev in the comparison value x*?

Runner's table 5b (and my comparison_value_by_mode): x* = g . h_t has almost no S_prev in it, although the runner
mode's part of x* has +0.4 to +0.65 on S_prev at e = 5-6 and the tape's part the opposite.

Question here: is that a cancellation between two things the network holds, or the way one fact looks in mode
coordinates?  The modes are not orthogonal, so a state change confined to a few neurons shows up as large opposite
shares in several modes.  Test: the exact derivative of x* with respect to the VALUE of the input that is S_prev,
    d x* / d S_prev = g . (d h_t / d S_prev)      (finite difference of the forward pass; g fixed by the on/off pattern),
split two ways:  by part (nine modes, pulse neurons), and by neuron group of h_t (comparators 1, 6, 7, 8; the other
nine non-pulse neurons; pulse neurons).

Guess before running: by neuron group every share is small (under 0.1 in size) at every e, i.e. the dependence of h_t
on S_prev sits in neurons that g barely reads, and "runner +0.5, tape -0.5" is one small neuron-level fact written in
non-orthogonal coordinates.  It fails if the comparators' share and the other nine neurons' share are each as large
as the mode shares and cancel.
Output: comparison_value_sprev_by_neuron.txt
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

ORD = np.array(ORD); COMP = [1, 6, 7, 8]; PULSE = [4, 5, 9]; WAVE = [0, 2, 3, 10, 11, 12, 13, 14, 15]
EPS = 1e-4
X, t = natural(np.random.default_rng(1222), 4_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8) & (q["Sv"] > 0)
X, q = X[m], {k: v[m] for k, v in q.items()}
n0 = len(X); r0 = np.arange(n0)
# column of the input that is S_prev: second largest among the columns before the event column 9 - a_new
ce = 9 - np.minimum(q["aM"], q["aS"])
Xb = np.where(np.arange(10)[None, :] < ce[:, None], X, -np.inf)
pos = np.argsort(Xb, 1)[:, -2]
assert np.allclose(X[r0, pos], q["Sv"])


def forward(X):
    h = np.zeros((len(X), 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    return h


def crossing(h, lo, hi):
    hW = h @ W.T
    names_new = lambda x: np.argmax(np.maximum(x[:, None] * w + hW, 0) @ U.T, 1) == 9
    ok = ~names_new(lo) & names_new(hi)
    lo, hi = lo.copy(), hi.copy()
    for _ in range(46):
        mid = (lo + hi) / 2
        nn = names_new(mid)
        hi = np.where(nn, mid, hi); lo = np.where(nn, lo, mid)
    return hi, ok, hW


h = forward(X)
sv = q["Sv"]; width = q["S"] - sv
lo0, hi0 = sv - width, q["S"] + 0.5 * (q["M"] - q["S"])
xs, ok, hW = crossing(h, lo0, hi0)
X1 = X.copy(); X1[r0, pos] += EPS
h1 = forward(X1)
xs1, ok1, _ = crossing(h1, lo0, hi0)
keep = ok & ok1
dh = (h1 - h) / EPS
pre = xs[:, None] * w + hW
D = pre > 0
s = np.maximum(pre, 0) @ U.T
s[:, 9] = -np.inf
j = np.argmax(s, 1)
vD = (U[9][None, :] - U[j]) * D
g = -(vD @ W) / (vD @ w)[:, None]
direct = (xs1 - xs) / EPS                       # derivative of x* by redoing the bisection
lin = (g * dh).sum(1)                           # the same from g . dh_t
keep &= np.abs(direct - lin) < 0.02             # drops states where the small change flips a neuron or the entry j
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]

shares = {}
for name in NAMES:
    z = dh[:, ORD] @ LEFT[name]
    p = (2 if IS_COMPLEX[name] else 1) * np.real(np.multiply.outer(z, RIGHT[name]))
    shares[name] = (g[:, ORD] * p).sum(1)
shares["pulse neurons"] = (g[:, PULSE] * dh[:, PULSE]).sum(1)
bymode = {"runner": shares["runner"], "level": shares["level"], "clock": shares["clock"],
          "tape (4 modes)": shares["h2"] + shares["alt"] + shares["h3"] + shares["short"],
          "transient + echo": shares["trans"] + shares["echo"], "pulse neurons": shares["pulse neurons"]}
byneuron = {"comparators 1, 6, 7, 8": (g[:, COMP] * dh[:, COMP]).sum(1),
            "other nine non-pulse": (g[:, WAVE] * dh[:, WAVE]).sum(1),
            "pulse neurons": shares["pulse neurons"]}
for k_ in COMP:
    byneuron[f"   comparator {k_}"] = g[:, k_] * dh[:, k_]

out = [f"main-case states, t <= 8, S_t > 0, S_prev > 0: {n0:,} (seed 1222); with a crossing before and after the change of S_prev by {EPS}: "
       f"{(ok & ok1).mean():.3f}; of those, g . dh_t agrees with the redone bisection within 0.02 in {keep.sum() / (ok & ok1).sum():.3f}",
       "d x* / d S_prev  (derivative with respect to the value of the input that is S_prev; means over states), e = 1..6", ""]
for kind, sel in (("after a new runner-up", nru), ("after an overtaking", ~nru)):
    out.append(f"== {kind}   states per e: " + " ".join(f"{(keep & sel & (e == k)).sum():7d}" for k in range(1, 7)))
    row = lambda v: " ".join(f"{v[keep & sel & (e == k)].mean():+7.3f}" for k in range(1, 7))
    out.append(f"   {'x* itself (redone bisection)':30s}" + row(direct))
    out.append("   split by part of h_t:")
    for name, v in bymode.items():
        out.append(f"      {name:27s}" + row(v))
    out.append("   split by neuron group of h_t:")
    for name, v in byneuron.items():
        out.append(f"      {name:27s}" + row(v))
    absn = np.abs(g * dh).sum(1)
    absm = sum(np.abs(v) for v in shares.values())
    out.append("   how much cancels: mean over states of the sum of the absolute shares (the shares themselves sum to d x*/d S_prev)")
    out.append(f"      {'over the 16 neurons':27s}" + " ".join(f"{absn[keep & sel & (e == k)].mean():7.3f}" for k in range(1, 7)))
    out.append(f"      {'over 9 modes + pulse group':27s}" + " ".join(f"{absm[keep & sel & (e == k)].mean():7.3f}" for k in range(1, 7)))
    out.append("   for scale, mean size of the change of h_t per unit of S_prev (|dh| summed over the group), and mean |g| summed over the group:")
    for name, idx in (("comparators", COMP), ("other nine", WAVE), ("pulse neurons", PULSE)):
        out.append(f"      {name:14s} |dh| " + " ".join(f"{np.abs(dh[:, idx]).sum(1)[keep & sel & (e == k)].mean():7.2f}" for k in range(1, 7))
                   + "    |g| " + " ".join(f"{np.abs(g[:, idx]).sum(1)[keep & sel & (e == k)].mean():7.3f}" for k in range(1, 7)))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "comparison_value_sprev_by_neuron.txt").write_text(txt + "\n", encoding="utf-8")
