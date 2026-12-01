"""Step 25 (diagnosis): is the value-independent term gamma max(aMp, aS) of clock7/clock10 the contribution of the
hidden negative inputs?  On states with S_t > 0, set every negative input other than M_{t-1}, S_t (and x_t at a new
maximum) to 0 and run the network again (y_cut; the order of the largest inputs is unchanged).  If the term is their
contribution, the mean of y - y_cut should follow gamma max(aMp, aS) with gamma about -0.065, and the residual of the
homogeneous clock6 should lose its dependence on max(aMp, aS) when y is replaced by y_cut.
Run:  python -B f25_offset.py > f25_offset.txt
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
from cand_factor import FORMULAS                                   # noqa: E402
from runner_given_four import AGE, y_final                         # noqa: E402
from runner_pairs_ages import states                               # noqa: E402

s = states(np.random.default_rng(7), 1_000_000, "normal")
X, t = s["X"], s["t"]
q = dict(Mp=s["Mp"], S=s["S"], aMp=s["aMp"], aS=s["aS"])
y = y_final(X)
keep = s["S"] > 0
inwin = AGE[None, :] <= t[:, None]
pinned = np.zeros_like(X, bool)
for a in (s["aMp"], s["aS"], np.zeros_like(t)):                     # the pair, and x_t (at a new maximum it is M_t)
    np.put_along_axis(pinned, (9 - a)[:, None], True, 1)
hidden_neg = inwin & ~pinned & (X < 0)
Xc = np.where(hidden_neg, 0.0, X)
y_cut = y_final(Xc)
aold = np.maximum(s["aMp"], s["aS"])
f6 = FORMULAS["clock6"][1](q)
print(f"states with S_t > 0: {keep.mean():.1%};  mean number of hidden negative inputs {hidden_neg[keep].sum(1).mean():.2f}")
print("\nby a_old = max(aMp, aS):  mean of y - y_cut | mean residual of clock6 with y | with y_cut | gamma a_old (clock7: -0.06544)")
for a in range(1, 10):
    g = keep & (aold == a)
    print(f"  a_old = {a}: {np.mean(y[g] - y_cut[g]):+.3f} | {np.mean(y[g] - f6[g]):+.3f} | {np.mean(y_cut[g] - f6[g]):+.3f} | {-0.06544 * a:+.3f}")
for name, target in (("y", y), ("y_cut", y_cut)):
    r = (target - f6)[keep]
    c = np.polyfit(aold[keep], r, 1)
    print(f"residual of clock6 against a_old, target {name}: slope {c[0]:+.4f}, intercept {c[1]:+.4f}")
