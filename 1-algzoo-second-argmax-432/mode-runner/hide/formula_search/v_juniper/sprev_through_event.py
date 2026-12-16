"""Juniper, 2026-12-13.  Recompute of Runner's "through the event" check, plus a split by route.

c = d h_(te-1) / d S_prev is the footprint of S_prev in the state before the event (finite difference).  It is split
into parts c_k (level, runner, clock, tape = 4 modes, fast = transient + echo, pulse neurons).  Each part is carried to
the state h_t through the on/off patterns the state really had (exact for a small change), and read with g, the
comparison readout (x* = g . h_t):   after_k = d x* / d S_prev through part k of the pre-event state.
Runner's result (comparison_value_through_event.txt): after a new runner-up every after_k is within 0.10; after an
overtaking runner and tape are positive (+0.1 to +0.5), the clock negative (-0.2 to -0.8), and they cancel.

New here: the event step is  h_te = D (w x + W h_(te-1)),  D = which neurons are on.  So for a change v of h_(te-1)
    D W v  =  W v  -  (1 - D) W v:
"carried" (as if every non-pulse neuron were on; pulse neurons as they really were) minus "removed by the
non-pulse neurons that are off at the event".  (A first version also treated the pulse neurons as on in "carried";
that put neuron 5's reading of the runner and echo modes, which is not there when neuron 5 is silent, into both
pieces with opposite signs.)  (W v)_n for a
comparator n is |w_n| times the change of its threshold, so the removed piece is the thresholds' reading of part k.
Each after_k is split into: carried, removed by off comparators, removed by other off neurons.

Guess before running (overtakings, e = 2..6): the clock's negative after_k is almost all "removed by off comparators"
(the comparators' thresholds read S_prev from the clock, and switching off writes that into runner and tape), while
runner's and tape's positive after_k are almost all "carried".  It fails if the clock's part is mostly carried.
Output: sprev_through_event.txt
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
from modes import IS_COMPLEX, LEFT, RIGHT                          # noqa: E402

ORD = np.array(ORD); COMP = [1, 6, 7, 8]; PULSE = [4, 5, 9]
EPS = 1e-4
GROUPS = {"level": ["level"], "runner": ["runner"], "clock": ["clock"], "tape (4 modes)": ["h2", "alt", "h3", "short"],
          "transient + echo": ["trans", "echo"]}
PROJ = {}
for gname, ks in GROUPS.items():
    m_ = np.zeros((16, 16))
    for k in ks:
        m_[np.ix_(ORD, ORD)] += (2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k]))
    PROJ[gname] = m_
m_ = np.zeros((16, 16)); m_[PULSE, PULSE] = 1; PROJ["pulse neurons"] = m_
assert np.abs(sum(PROJ.values()) - np.eye(16)).max() < 1e-9

X, t = natural(np.random.default_rng(1225), 3_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8) & (q["Sv"] > 0)
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X); r = np.arange(n)
ce = 9 - np.minimum(q["aM"], q["aS"])                       # event column
Xb = np.where(np.arange(10)[None, :] < ce[:, None], X, -np.inf)
pos = np.argsort(Xb, 1)[:, -2]                              # column of the input that is S_prev
assert np.allclose(X[r, pos], q["Sv"])


def forward(X):
    """final state, the state just before the event step, and the on/off pattern at every step."""
    h = np.zeros((n, 16)); hb = np.zeros((n, 16)); pat = np.zeros((n, 10, 16), bool)
    for c in range(10):
        hb = np.where((ce == c)[:, None], h, hb)
        pre = X[:, c, None] * w + h @ W.T
        pat[:, c] = pre > 0
        h = np.maximum(pre, 0)
    return h, hb, pat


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


h, hb, pat = forward(X)
sv = q["Sv"]; width = q["S"] - sv
lo0, hi0 = sv - width, q["S"] + 0.5 * (q["M"] - q["S"])
xs, ok, hW = crossing(h, lo0, hi0)
X1 = X.copy(); X1[r, pos] += EPS
h1, hb1, pat1 = forward(X1)
xs1, ok1, _ = crossing(h1, lo0, hi0)
cvec = (hb1 - hb) / EPS                                      # footprint of S_prev before the event
pre = xs[:, None] * w + hW
Dx = pre > 0
s = np.maximum(pre, 0) @ U.T
s[:, 9] = -np.inf
j = np.argmax(s, 1)
vD = (U[9][None, :] - U[j]) * Dx
g = -(vD @ W) / (vD @ w)[:, None]
direct = (xs1 - xs) / EPS


def carry(v, first):
    """push a change through the steps after the event (first = True: v is a change of h_(te-1), apply the event step
    as if every neuron were on and return also what the off neurons remove there)."""
    out = v.copy(); rem_c = np.zeros_like(v); rem_o = np.zeros_like(v)
    for c in range(10):
        at, after = (ce == c)[:, None], (ce < c)[:, None]
        u = out @ W.T
        if first:
            off = ~pat[:, c]
            off[:, PULSE] = False                           # pulse neurons keep their real on/off state in "carried"
            rc = np.zeros_like(v); rc[:, COMP] = (u * off)[:, COMP]
            ro = u * off - rc
            u = u.copy(); u[:, PULSE] *= pat[:, c][:, PULSE]
            rem_c = np.where(at, rc, np.where(after, (rem_c @ W.T) * pat[:, c], rem_c))
            rem_o = np.where(at, ro, np.where(after, (rem_o @ W.T) * pat[:, c], rem_o))
        out = np.where(at, u, np.where(after, u * pat[:, c], out))
    return out, rem_c, rem_o


res = {}
total = np.zeros(n)
for gname, P in PROJ.items():
    ca, rc, ro = carry(cvec @ P.T, True)
    a, b, c_ = (g * ca).sum(1), -(g * rc).sum(1), -(g * ro).sum(1)
    res[gname] = (a + b + c_, a, b, c_)
    total += a + b + c_
keep = ok & ok1 & (np.abs(total - direct) < 0.02) & (pat == pat1).all((1, 2))
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]

out = [f"main-case states, t <= 8, S_t > 0, S_prev > 0: {n:,} (seed 1225); usable (crossing before and after, no on/off change, "
       f"parts add up to the redone bisection within 0.02): {keep.mean():.3f}",
       "d x* / d S_prev through each part of the pre-event state; means over states; columns e = 1..6",
       "per part: total = carried (every non-pulse neuron on at the event) + removed by off comparators + removed by other off non-pulse neurons", ""]
for kind, sel in (("after a new runner-up", nru), ("after an overtaking", ~nru)):
    out.append(f"== {kind}   states per e: " + " ".join(f"{(keep & sel & (e == k)).sum():7d}" for k in range(1, 7)))
    row = lambda v: " ".join(f"{v[keep & sel & (e == k)].mean():+7.3f}" for k in range(1, 7))
    out.append(f"   {'x* itself (redone bisection)':34s}" + row(direct))
    for gname, (tot, a, b, c_) in res.items():
        out.append(f"   {gname:34s}" + row(tot))
        out.append(f"      {'carried':31s}" + row(a))
        out.append(f"      {'removed by off comparators':31s}" + row(b))
        out.append(f"      {'removed by other off neurons':31s}" + row(c_))
    out.append(f"   {'all parts: carried':34s}" + row(sum(v[1] for v in res.values())))
    out.append(f"   {'all parts: off comparators':34s}" + row(sum(v[2] for v in res.values())))
    out.append(f"   {'all parts: other off neurons':34s}" + row(sum(v[3] for v in res.values())))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "sprev_through_event.txt").write_text(txt + "\n", encoding="utf-8")
