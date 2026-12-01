"""Average the SUMMARY tables of the runs pairs_exact_seed_*.txt (independent seeds, equal sizes).

Run:  python -B combine.py > combined.txt
"""
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
runs, var_y = [], []
for f in sorted(HERE.glob("pairs_exact_seed_*.txt")):
    text = f.read_text(encoding="utf-8")
    head, body = text[text.index("SUMMARY"):].split("\n", 1)
    var_y.append([float(v) for v in re.search(r"Var\(y\) = ([\d.]+) \+- ([\d.]+)", head).groups()])
    rows = [line.split() for line in body.splitlines()[1:] if line.strip()]
    names = [r[0] for r in rows]
    runs.append(np.array([[float(v) for v in r[1:]] for r in rows]))
    print(f"{f.name}: {head.strip()}")
R, var_y = np.array(runs), np.array(var_y)          # R: (runs, subsets, columns)
n = len(R)
vy, vy_se = var_y[:, 0].mean(), np.sqrt((var_y[:, 1] ** 2).sum()) / n
V, se = R[:, :, 0].mean(0), np.sqrt((R[:, :, 1] ** 2).sum(0)) / n
D, d_se = R[:, :, 4].mean(0), np.sqrt((R[:, :, 5] ** 2).sum(0)) / n
tot, tot_se = R[:, :, 6].mean(0), np.sqrt((R[:, :, 7] ** 2).sum(0)) / n
chi2 = (((R[:, :, 0] - V) / R[:, :, 1]) ** 2).sum(0)   # scatter of V between runs, n - 1 degrees of freedom
ratio = V / vy
ratio_se = ratio * np.sqrt((se / V) ** 2 + (vy_se / vy) ** 2)

print(f"\n{n} runs combined.   Var(y) = {vy:.4f} +- {vy_se:.4f}")
print("Mp = M_{t-1}, Sp = S_{t-1}, M = M_t, S = S_t.   V = E[Var(y | fixed)].   check d and total: see pairs_exact.py")
print(f"{'fixed':<11}{'V':>9}{'s.e.':>8}{'V/Var(y)':>10}{'s.e.':>8}{'check d':>9}{'s.e.':>8}{'total':>9}{'s.e.':>8}"
      f"{'chi2':>7}{'max|z1|':>8}{'max|z2|':>8}{'bad':>5}")
for i, name in enumerate(names):
    print(f"{name:<11}{V[i]:>9.4f}{se[i]:>8.4f}{ratio[i]:>10.4f}{ratio_se[i]:>8.4f}{D[i]:>9.4f}{d_se[i]:>8.4f}"
          f"{tot[i]:>9.4f}{tot_se[i]:>8.4f}{chi2[i]:>7.2f}{R[:, i, 8].max():>8.2f}{R[:, i, 9].max():>8.2f}{int(R[:, i, 10].sum()):>5d}")
print(f"(chi2: scatter of V between the runs, {n - 1} degrees of freedom; max|z|: largest over the runs)")

full = V[names.index("Mp,Sp,M,S")]
print("\nRise of V when one value is removed from a fixed pair, and each pair against all four fixed:")
for i, name in enumerate(names):
    if name.count(",") == 1:
        a, b = name.split(",")
        print(f"  {name:<6} V = {V[i]:.3f}   only {a}: {V[names.index(a)]:.3f}   only {b}: {V[names.index(b)]:.3f}"
              f"   pair minus all four: {V[i] - full:+.3f}  ({(V[i] - full) / vy * 100:+.2f}% of Var(y))")
