"""Juniper, 2026-12-30 (angle 'run the explanation').  The mark rule, from the weights and from the measured units.

Candidate rule: when the input x_t is above the threshold of comparator n (by k_n = x_t - theta_n) or above neuron 4's
(by k_4), every older input's remembered value changes by  sum_n K_n(a) k_n,  a = its age at step t.  One table K, the
same at every step.  With all four comparators passed this would be the release of the old maximum and the scrambling of
the others; with some of them, what a new runner-up does.

A (weights only).  K_n(a) predicted from one linear step: a threshold raised by 1 is |w_n| more activity on neuron n; one
   step later that is W[:, n] |w_n| on the state (non-pulse neurons on, neuron 5 on, neuron 9 off or on), read by the score
   rows; a remembered value is a score against the newest place, divided by 61.8.
B (measured).  From juniper_30_units_data.npz: change of each old input's remembered value at step t, regressed on the five
   kicks, one fit per age.  Variance left, and the fitted table next to A.
Guesses written before running: (1) the measured table correlates above 0.9 with A; (2) the fit leaves less than 15% of
the variance of the changes at steps where at least one kick is non-zero; (3) for every age the four comparators' entries
of K add up to within 0.1 of zero, so that the size of a new maximum drops out.
Output: juniper_31_marks.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, w

out = []
P = out.append
COMP = [7, 1, 6, 8]
names = ["7", "1", "6", "8", "4"]


def table(on9):
    D = np.ones(16); D[4] = 0; D[9] = on9
    K = np.zeros((5, 9))                                   # rows: comparators 7, 1, 6, 8, neuron 4; columns: age 0..8 at the kick
    for r, nrn in enumerate(COMP + [4]):
        v = D * W[:, nrn] * abs(w[nrn])                    # the state one step later, per unit of threshold passed
        for a in range(9):
            K[r, a] = (U[9 - (a + 1)] - U[9]) @ v / 61.8
    return K


for on9 in (0, 1):
    K = table(on9)
    P(f"A. Predicted from the weights, neuron 9 {'on' if on9 else 'off'} at the next step.  Change of a remembered value per unit by which the input passes the threshold;")
    P("   columns: age of the remembered input at that step, 0 (the input itself) to 8")
    for r in range(5):
        P(f"   {'comparator' if r < 4 else 'neuron':10s} {names[r]}: " + " ".join(f"{v:+6.2f}" for v in K[r]))
    P("   four comparators added:  " + " ".join(f"{v:+6.2f}" for v in K[:4].sum(0)))
KA = table(0)

d = np.load(HERE / "juniper_30_units_data.npz")
X, R, F, TOP, TH = d["X"], d["V"], d["F"], d["TOP"], d["TH"]
n = len(X)
P("")
P(f"B. Measured on {n} sequences, steps t = 3..9.  dr = change of an old input's remembered value at step t; kicks from the levels before x_t.")
rows = []
KB = np.full((5, 9), np.nan)
tot_all = res_all = 0.0
for a in range(1, 9):
    ks, ys = [], []
    for t in range(max(3, a), 10):
        i = t - a                                           # position of the input that is a steps old at step t
        x = X[:, t]
        k = np.column_stack([np.maximum(x - TH[:, t - 1, c], 0) for c in range(4)] + [np.maximum(x - TOP[:, t - 1], 0)])
        y = R[:, t, i] - R[:, t - 1, i]
        ok = np.isfinite(y) & np.isfinite(k).all(1) & (k.max(1) > 0)
        ks.append(k[ok]); ys.append(y[ok])
    k, y = np.vstack(ks), np.concatenate(ys)
    b = np.linalg.lstsq(k, y, rcond=None)[0]
    KB[:, a] = b
    res = np.sum((y - k @ b) ** 2); tot = np.sum(y ** 2)
    resA = np.sum((y - k @ KA[:, a]) ** 2)
    tot_all += tot; res_all += res
    rows.append(f"   age {a}: {len(y):7d} changes, rms {np.sqrt(tot / len(y)):.3f}; left by the fit {res / tot:.3f}; left by table A {resA / tot:.3f}   fitted: " + " ".join(f"{v:+6.2f}" for v in b))
P("   (variance left is against 'no change'; fitted columns: comparators 7, 1, 6, 8, neuron 4)")
out += rows
P(f"   all ages together: left by the fit {res_all / tot_all:.3f}")
m = np.isfinite(KB[:, 1:]).all(0)
P(f"   correlation between the fitted table and table A (ages 1..8, 40 entries): {np.corrcoef(KB[:, 1:].ravel(), KA[:, 1:].ravel())[0, 1]:+.3f}")
P("   fitted table by row:")
for r in range(5):
    P(f"   {'comparator' if r < 4 else 'neuron':10s} {names[r]}: " + " ".join(f"{v:+6.2f}" for v in KB[r, 1:]))
P("   four comparators added:  " + " ".join(f"{v:+6.2f}" for v in KB[:4, 1:].sum(0)))
np.save(HERE / "juniper_31_marks_fitted.npy", KB)
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_31_marks.txt").write_text(txt + "\n", encoding="utf-8")
