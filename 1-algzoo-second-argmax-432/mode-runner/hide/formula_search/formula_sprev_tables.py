"""Main case with S_prev: decay of S_prev's coefficient and the free tables over (e, o). Run: python -B formula_sprev_tables.py"""
import sys; sys.dont_write_bytecode = True
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np, formula_sprev as F
fit, test = F.collect(51), F.collect(52)
table = lambda e, o: [float(e == k and o == oo) for k in range(1, 8) for oo in (False, True)]
for r in (0.90, 0.93, 0.95, 0.9735, 1.0, 1.03):
    f, t_, k, th = F.fit_score(fit, test, [table, table, table], (0.97349, 0.97349, r))
    print(f"S_prev decay {r}: {f:.3%} / {t_:.3%}")
f, t_, k, th = F.fit_score(fit, test, [table, table, table])
names = ["c_M", "c_S", "c_Sprev"]
for v in range(3):
    T = th[14 * v:14 * v + 14].reshape(7, 2)
    print(names[v], "new runner-up:", " ".join(f"{x:.2f}" for x in T[:, 0]), "| overtaking:", " ".join(f"{x:.2f}" for x in T[:, 1]))
