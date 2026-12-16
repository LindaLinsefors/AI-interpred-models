"""Main case with S_prev, share form: zeta = 0.9735^a_new [c_M M_t + c_S(e,o) S_t + (K - c_S(e,o)) S_prev]. Run: python -B formula_sprev_share.py"""
import sys; sys.dont_write_bytecode = True
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np, formula_sprev as F
fit, test = F.collect(51), F.collect(52)
T = np.array([[1, 0, 0], [0, 1, 0], [0, -1, 1]], float)   # columns: values (M, S - Sp, Sp)
tr = lambda st: {c: [T.T @ s[0] @ T, T.T @ s[1], s[2], s[3], s[4]] for c, s in st.items()}
fit2, test2 = tr(fit), tr(test)
table = lambda e, o: [float(e == k and o == oo) for k in range(1, 8) for oo in (False, True)]
const = lambda e, o: [1.0]
split = lambda e, o: [1.0 - o, float(o)]
for name, b in [("share form: c_M const, c_S table(e,o), total K const", [const, table, const]),
                ("share form: c_M split, c_S table(e,o), total K split", [split, table, split])]:
    f, t_, k, th = F.fit_score(fit2, test2, b)
    print(f"{f:.3%} / {t_:.3%} ({k} numbers) {name}")
    print("   c_M", np.round(th[:len(b[0](1, 0))], 2), " K", np.round(th[-len(b[2](1, 0)):], 2))
    Ttab = th[len(b[0](1, 0)):len(b[0](1, 0)) + 14].reshape(7, 2)
    print("   c_S new runner-up:", np.round(Ttab[:, 0], 2), " overtaking:", np.round(Ttab[:, 1], 2))
