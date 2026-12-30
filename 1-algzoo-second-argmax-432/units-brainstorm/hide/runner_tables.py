"""Runner, 2026-12-30 (units brainstorm). Do three of our lookup tables follow from ONE pattern and the weights, without a fit?

The pattern: what neuron 4 writes when a maximum arrives, followed for e steps by the resting map.  With the thresholds it
gives for the four comparators,  theta_n = S + rho_n(e) (M - S).
 (A) rho_n(e), measured in formula_main_case.md table 3 (after an overtaking).
 (B) k(e, e_S): Juniper's table (network-overview/hide/handover_normalise.txt): rise of score(old maximum) - score(old
     runner-up) per unit of the old lead at an overtaking.  Prediction: the comparators' content, minus the lead times
     sum_n rho_n(e) |w_n| e_n, disappears; read by the scores at ages e and e_S.
 (C) c(e): rise of the runner coordinate per unit of the old lead at an overtaking (formula_main_case.md eq. 6, measured).
     Also the "area" argument: sum_n kappa_n = 0, so c(e) cannot be positive for every e unless the windows differ in area.
 (D) two score vectors: wave neurons' part m(a) against the input's own value x_a, comparators' part V(a) against the
     largest of the OTHER inputs T_a, within states (differences to the runner-up's entry), quiet final states.
Output: runner_tables.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, LEFT, U, W, o, w                            # noqa: E402
from common import sample                                                # noqa: E402

C = [1, 6, 7, 8]; aw = np.abs(w[C])
rho = np.zeros((10, 4)); v = W[o, 4] * w[4]                               # rho[e], e = 1..9
rho[1] = W[C, 4] * w[4] / aw
for e in range(2, 10):
    rho[e] = W[np.ix_(C, o)] @ v / aw; v = A @ v
meas = np.array([[.84, -.01, .30, .84, 1.26, 1.36, 1.11], [-.04, .69, 1.05, 1.17, 1.07, .83, .58],
                 [1.02, 1.01, 1.00, .87, .71, .61, .61], [-.03, .31, .05, .06, .43, .95, 1.34]]).T
np.set_printoptions(precision=2, suppress=True, linewidth=200)
out = ["(A) rho_n(e), e = 1..7: from neuron 4's pattern | measured"]
for i, n in enumerate(C):
    out.append(f"   n = {n}: " + " ".join(f"{x:+5.2f}" for x in rho[1:8, i]) + "  | " + " ".join(f"{x:+5.2f}" for x in meas[:, i])
               + f"   rms difference {np.sqrt(np.mean((rho[1:8, i] - meas[:, i]) ** 2)):.3f}")
Us = U[::-1]
G = np.zeros((10, 10))                                                    # G[a, e]: score at age a per unit lead of a maximum e old
for e in range(1, 10):
    G[:, e] = -(Us[:, C] * aw) @ rho[e]
J = np.array([[np.nan, 18.1, 57.5, 118.2, 158.1, 142.0], [24.6, np.nan, 14.9, 74.1, 139.0, 174.1], [67.1, 20.8, np.nan, 29.6, 91.3, 153.2],
              [96.9, 50.1, 18.3, np.nan, 32.8, 94.5], [113.8, 87.1, 58.5, 25.7, np.nan, 25.7], [130.8, 130.2, 110.5, 69.0, 25.8, np.nan]])
Pk = np.array([[G[e, e] - G[s, e] if e != s else np.nan for s in range(2, 8)] for e in range(2, 8)])
k = ~np.isnan(J)
out += ["", "(B) k(e, e_S), rows e = 2..7, columns e_S = 2..7: predicted from the weights | Juniper's fitted table"]
for i in range(6):
    out.append(f"   e = {i + 2}: " + " ".join("     . " if np.isnan(x) else f"{x:6.1f} " for x in Pk[i]) + " | " +
               " ".join("     . " if np.isnan(x) else f"{x:6.1f} " for x in J[i]))
out.append(f"   correlation {np.corrcoef(Pk[k], J[k])[0, 1]:.3f}, slope of table on prediction {np.polyfit(Pk[k], J[k], 1)[0]:.2f}, "
           f"rms difference {np.sqrt(np.mean((Pk[k] - J[k]) ** 2)):.1f} (table's sd {J[k].std():.1f})")
kap = LEFT["runner"].real[[list(o).index(n) for n in C]] * aw / w[4]
c = -(rho[1:10] @ kap)
out += ["", "(C) c(e), e = 1..9 from neuron 4's pattern: " + " ".join(f"{x:+5.2f}" for x in c),
        "    measured (e = 1..7):                     +4.40 +4.30 +5.00 +3.50 +0.50 -2.30 -3.60",
        f"    kappa = {kap} (sum {kap.sum():+.2f});  windows K_n = 1 - rho_n, area over e = 1..9: {(1 - rho[1:10]).sum(0)}"]

N = 300_000
X = sample(N, seed=1241); h = np.zeros((N, 16)); f5 = np.zeros((N, 10), bool)
for t in range(10):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    if t:
        f5[:, t - 1] = h[:, 5] > 0
od = np.argsort(X, 1); pM, pS = od[:, -1], od[:, -2]; R = np.arange(N); M, S = X[R, pM], X[R, pS]
q = (S > 0) & (pM < 8) & (pS < 8)
V = h[:, C] @ U[:, C].T; m = h @ U.T - V
r = []
for p in range(8):
    k2 = q & (p != pS) & f5[:, p]                                         # marked inputs, and the maximum
    Ta = np.where(p == pM, S, M)
    r.append(np.stack([(m[:, p] - m[R, pS])[k2], (V[:, p] - V[R, pS])[k2], (X[:, p] - S)[k2], (Ta - M)[k2], (p == pM)[k2], M[k2]], 1))
D = np.concatenate(r); ism = D[:, 4] == 1
out += ["", "(D) quiet final states; entries of marked inputs (neuron 5 fired) minus the runner-up's entry"]
for lab, kk in (("the maximum's entry", ism), ("other marked inputs' entries", ~ism)):
    d = D[kk]
    s1 = (d[:, 0] @ d[:, 2]) / (d[:, 2] @ d[:, 2])
    line = f"   {lab:30s} n = {len(d):,}:  wave part m on (x_a - S): slope {s1:+.1f} (R2 through 0: {1 - ((d[:, 0] - s1 * d[:, 2]) ** 2).sum() / (d[:, 0] ** 2).sum():.2f})"
    if lab.startswith("the max"):
        s2 = (d[:, 1] @ d[:, 3]) / (d[:, 3] @ d[:, 3])
        line += f";  comparators' part V on (T_a - M) = -(M - S): slope {s2:+.1f} (R2 {1 - ((d[:, 1] - s2 * d[:, 3]) ** 2).sum() / (d[:, 1] ** 2).sum():.2f})"
    else:
        line += f";  comparators' part V: mean {np.mean(d[:, 1] / d[:, 5]):+.1f} M, sd {np.std(d[:, 1] / d[:, 5]):.1f} M (law: 0)"
    out.append(line)
    tot = d[:, 0] + d[:, 1]
    out.append(f"        whole score difference / M: mean {np.mean(tot / d[:, 5]):+.1f}, sd {np.std(tot / d[:, 5]):.1f}")
txt = "\n".join(out)
print(txt)
(HERE / "runner_tables.txt").write_text(txt + "\n", encoding="utf-8")
