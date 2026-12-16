"""Juniper, 2026-12-12.  Independent recompute of Runner's comparator7_routes result (written without reading that script).

Runner's claim: after a new runner-up at e >= 4, the fitted coefficient of comparator 7's kink is about -5.4 where the
weights give -6.43 (two steps after the event: 0.9735^2 kappa_7 - 1.33), because in most states where the new input x
is above theta_7, neuron 4 also fires at the event step (theta_4 has sagged to near theta_7), and neuron 4's pulse
adds a positive amount.

Test here: states of the main case, new runner-up two steps ago (a_new = 2), e >= 4.  For each state the slope
    d zeta_runner(t_e + 2) / d x_(t_e)        (finite difference, later inputs kept; zeta in units of w_4)
is computed, keeping only states where the small change flips no neuron at t_e, t_e + 1, t_e + 2.  States are grouped
by (comparator 7 off or on at t_e) x (neuron 4 fires or not at t_e), and by the on/off pattern of comparators 1, 6, 8.

If Runner is right:  slope(7 off, 4 silent) - slope(7 on, 4 silent)  is near the weights' -6.43 within one pattern of
comparators 1, 6, 8, and  slope(7 off, 4 fires) - slope(7 off, 4 silent)  is positive, about +2 to +3.5.
If something else cancels neuron 5's part, the first difference is near -5 even with neuron 4 silent.
Output: kink7_neuron4.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path[:0] = [str(FS), str(FS.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402

ORD = np.array(ORD)
X, t = natural(np.random.default_rng(1220), 4_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (q["aS"] == 2) & (q["aM"] - q["aS"] >= 4)
X = X[m]; e = (q["aM"] - q["aS"])[m]
n = len(X)


def run(X):
    """final zeta_runner / w_4, the state before the event step, and the on/off pattern at the last three steps."""
    h = np.zeros((len(X), 16)); pat = []
    for c in range(10):
        if c == 7:
            hprev = h
        pre = X[:, c, None] * w + h @ W.T
        h = np.maximum(pre, 0)
        if c >= 7:
            pat.append(pre > 0)
    return h[:, ORD] @ L, hprev, np.concatenate(pat, 1)


EPS = 1e-4
y0, hprev, p0 = run(X)
X1 = X.copy(); X1[:, 7] += EPS
y1, _, p1 = run(X1)
same = (p0 == p1).all(1)
slope = (y1 - y0) / EPS
on = p0[:, :16]                                              # on/off at the event step
off7, fire4 = ~on[:, 7], on[:, 4]
pat = on[:, 1] * 4 + on[:, 6] * 2 + on[:, 8] * 1             # comparators 1, 6, 8 on (1) or off (0)
x = X[:, 7]
th = lambda k: -(hprev @ W[k]) / w[k]                        # threshold of neuron k at the event step
th4, th7 = th(4), th(7)
Mold = np.max(X[:, :7], 1)

out = [f"main case, new runner-up two steps ago, e >= 4: {n} states (seed 1220); no neuron flips under the step of {EPS}: {same.mean():.4f}",
       "slopes d zeta_runner(t_e+2) / d x_te, zeta in units of w_4", ""]
out.append("neuron 4 fires at the event step, share of states:      e = 4, 5, 6, 7, all")
for lab, g in (("comparator 7 off (x above theta_7)", off7), ("comparator 7 on", ~off7)):
    out.append(f"  {lab:36s}" + " ".join(f"{fire4[g & (e == k)].mean():6.3f}" if (g & (e == k)).any() else "     -" for k in (4, 5, 6, 7))
               + f" {fire4[g].mean():6.3f}   (states: {g.sum()})")
out.append("  (theta_7 - theta_4) / old maximum, median:        " + " ".join(f"{np.median(((th7 - th4) / Mold)[e == k]):+6.3f}" for k in (4, 5, 6, 7)))
out.append("")
out.append("mean slope by group, within one on/off pattern of comparators 1, 6, 8 (patterns with at least 300 states in the first group)")
out.append(f"{'pattern 1,6,8':>14s}{'7 on, 4 silent':>22s}{'7 off, 4 silent':>22s}{'7 off, 4 fires':>22s}{'off-on, 4 silent':>18s}{'4 fires - silent':>18s}")
ok = same
for pv in np.unique(pat):
    g = ok & (pat == pv)
    a, b, c = g & ~off7 & ~fire4, g & off7 & ~fire4, g & off7 & fire4
    if a.sum() < 300:
        continue
    f = lambda k: f"{slope[k].mean():+8.3f} (n {k.sum():6d})" if k.sum() >= 30 else f"{'-':>8s} (n {k.sum():6d})"
    d1 = f"{slope[b].mean() - slope[a].mean():+18.3f}" if b.sum() >= 30 else f"{'-':>18s}"
    d2 = f"{slope[c].mean() - slope[b].mean():+18.3f}" if min(b.sum(), c.sum()) >= 30 else f"{'-':>18s}"
    name = "".join("on " if (pv >> s) & 1 else "off " for s in (2, 1, 0))
    out.append(f"{name:>14s}{f(a):>22s}{f(b):>22s}{f(c):>22s}{d1}{d2}")
out.append("")
out.append("spread of the slope inside each group (all patterns pooled): mean, sd")
for lab, g in (("7 on, 4 silent", ok & ~off7 & ~fire4), ("7 off, 4 silent", ok & off7 & ~fire4), ("7 off, 4 fires", ok & off7 & fire4),
               ("7 on, 4 fires", ok & ~off7 & fire4)):
    out.append(f"  {lab:18s} n {g.sum():7d}   {slope[g].mean():+7.3f}  {slope[g].std():6.3f}")
out.append("")
out.append("from the weights: 0.9735^2 kappa_7 - 1.33 = -6.43 for (7 off) - (7 on) with nothing else changing")
txt = "\n".join(out)
print(txt)
(HERE / "kink7_neuron4.txt").write_text(txt + "\n", encoding="utf-8")
