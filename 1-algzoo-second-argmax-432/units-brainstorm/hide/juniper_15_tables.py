"""Juniper, 2026-12-30 (units brainstorm, round 3). Recompute Runner's claim that three of our tables follow from the
response to one lone maximum and the weights, with no fitted number.  Written without opening Runner's scripts
(I have seen the printed result in runner_tables.txt).

Lone maximum: x = (1, 0, 0, ...).  p_e = the real state when the maximum is e steps old (ReLUs included).
(A) rho_n(e): comparator n's threshold for the next input when the maximum is e steps old = (W p_(e-1))[n] / |w_n|,
    against MY measurement of where those thresholds sit between S and M in real states (medians by age of the
    maximum, states with M - S > 0.2 M; juniper_06_levels.txt) -- not Runner's measured table.
(B) k(e, e_S): the old maximum's score rises over the old runner-up's by k (M_old - S_old) at a new maximum
    (table A1 of network-overview/report.md, from handover_normalise.txt).  Prediction: the comparators' votes vanish,
    k = -(U[9 - e, C] - U[9 - e_S, C]) . p_e[C].
(C) c(e): rise of the runner coordinate / w_4 at an overtaking per unit of lead = - sum_n kappa_n rho_n(e),
    kappa_n = l_runner[n] |w_n| / w_4.  Measured row quoted from formula_main_case.md: 4.4 4.3 5.0 3.5 0.5 -2.3 -3.6.
Output: juniper_15_tables.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD   # noqa: E402
from modes import LEFT   # noqa: E402

out = []
P = out.append
C = [1, 6, 7, 8]
x = np.zeros(10); x[0] = 1.0
p = []
h = np.zeros((1, 16))
for t in range(10):
    h = step(h, x[[t]])
    p.append(h[0].copy())                      # p[e] = state when the maximum is e steps old

# (A)
rho = {n: [(W @ p[e - 1])[n] / abs(w[n]) for e in range(1, 8)] for n in C}
mine = {7: [1.03, 1.02, 1.01, 0.87, 0.68, 0.55, 0.56], 1: [0.83, -0.07, 0.22, 0.80, 1.31, 1.43, 1.14],
        6: [-0.07, 0.63, 1.05, 1.20, 1.08, 0.80, 0.50], 8: [-0.01, 0.33, 0.05, 0.03, 0.41, 0.98, 1.42]}
P("(A) rho_n(e), e = 1..7: lone maximum | my medians over real states with M - S > 0.2 M")
for n in C:
    d = np.array(rho[n]) - np.array(mine[n])
    P(f"   n = {n}: " + " ".join(f"{v:+.2f}" for v in rho[n]) + "  |  " + " ".join(f"{v:+.2f}" for v in mine[n])
      + f"   rms difference {np.sqrt((d ** 2).mean()):.3f}   largest {np.abs(d).max():.2f}")
rho4 = [-(W @ p[e - 1])[4] / w[4] for e in range(1, 8)]
mine4 = [0.98, 0.96, 0.94, 0.85, 0.72, 0.63, 0.62]
d = np.array(rho4) - np.array(mine4)
P("   neuron 4: " + " ".join(f"{v:+.2f}" for v in rho4) + "  |  " + " ".join(f"{v:+.2f}" for v in mine4)
  + f"   rms difference {np.sqrt((d ** 2).mean()):.3f}")
P("")

# (B)
A1 = {2: [None, 18.1, 57.5, 118.2, 158.1, 142.0], 3: [24.6, None, 14.9, 74.1, 139.0, 174.1],
      4: [67.1, 20.8, None, 29.6, 91.3, 153.2], 5: [96.9, 50.1, 18.3, None, 32.8, 94.5],
      6: [113.8, 87.1, 58.5, 25.7, None, 25.7], 7: [130.8, 130.2, 110.5, 69.0, 25.8, None]}
pred, meas = [], []
P("(B) k(e, e_S), rows e = 2..7, columns e_S = 2..7: from the lone maximum | table A1")
for e in range(2, 8):
    row = []
    for j, eS in enumerate(range(2, 8)):
        if eS == e:
            row.append(None); continue
        k = -(U[9 - e, C] - U[9 - eS, C]) @ p[e][C]
        row.append(k); pred.append(k); meas.append(A1[e][j])
    P(f"   e = {e}: " + " ".join("      ." if v is None else f"{v:7.1f}" for v in row) + "  |  "
      + " ".join("      ." if v is None else f"{v:7.1f}" for v in A1[e]))
pred, meas = np.array(pred), np.array(meas)
slope = (pred @ meas) / (pred @ pred)
P(f"   correlation {np.corrcoef(pred, meas)[0, 1]:.3f}; table = {slope:.2f} x prediction (through 0); rms difference "
  f"{np.sqrt(((meas - pred) ** 2).mean()):.1f}; after the factor {np.sqrt(((meas - slope * pred) ** 2).mean()):.1f}; "
  f"sd of the table {meas.std():.1f}")
# the one-number cosine form for comparison
ee = np.array([(e, eS) for e in range(2, 8) for eS in range(2, 8) if e != eS])
cosf = 1 - np.cos(np.radians(42.75 * (ee[:, 0] - ee[:, 1])))
K = (cosf @ meas) / (cosf @ cosf)
P(f"   for comparison K (1 - cos(42.75 (e - e_S))): K = {K:.1f}, correlation {np.corrcoef(cosf, meas)[0, 1]:.3f}, "
  f"rms difference {np.sqrt(((meas - K * cosf) ** 2).mean()):.1f}")
P("   does the lone-maximum prediction beat the cosine form? rms 'after the factor' above against the cosine's rms.")
P("")

# (C)
o = list(ORD)
lr = np.real(LEFT["runner"])
kappa = np.array([lr[o.index(n)] * abs(w[n]) / w[4] for n in C])
c = [-(kappa @ np.array([rho[n][e - 1] for n in C])) for e in range(1, 8)]
P(f"(C) kappa (neurons 1, 6, 7, 8) = {np.round(kappa, 2)}, sum {kappa.sum():+.2f}")
P("    c(e), e = 1..7, from the lone maximum: " + " ".join(f"{v:+.2f}" for v in c))
P("    measured (formula_main_case.md):       +4.40 +4.30 +5.00 +3.50 +0.50 -2.30 -3.60")
m = np.array([4.4, 4.3, 5.0, 3.5, 0.5, -2.3, -3.6])
P(f"    rms difference {np.sqrt(((np.array(c) - m) ** 2).mean()):.2f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_15_tables.txt").write_text(txt + "\n", encoding="utf-8")
