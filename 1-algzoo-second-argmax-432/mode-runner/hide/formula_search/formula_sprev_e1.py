"""Main case with S_prev+: does a level + clock cosine in e fit once e = 1 gets its own number? (after the mode split
showed the clock carrying the switch and a pulse write at e = 1).  Run: python -B formula_sprev_e1.py > formula_sprev_e1.txt"""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np, formula_sprev as F
fit, test = F.collect(51), F.collect(52)
W42 = 42.75 * np.pi / 180
lc = lambda e, o: [1.0, np.cos(W42 * e), np.sin(W42 * e)]
lc1 = lambda e, o: lc(e, o) + [float(e == 1)]
spl = lambda g: (lambda e, o: [x * s for s in (1.0 - o, float(o)) for x in g(e, o)])
const = lambda e, o: [1.0]
split = lambda e, o: [1.0 - o, float(o)]
table = lambda e, o: [float(e == k and o == oo) for k in range(1, 8) for oo in (False, True)]
for name, b in [("tables (reference)", [table, table, table]),
                ("c_M const; S_t, S_prev level + clock cosine", [const, lc, lc]),
                ("... + 1[e=1] on S_t and S_prev", [const, lc1, lc1]),
                ("... all split by event type", [split, spl(lc1), spl(lc1)]),
                ("c_M split; level + cosine + 1[e=1] split", [split, spl(lc1), spl(lc1)])]:
    f, t_, k, th = F.fit_score(fit, test, b)
    print(f"{f:.3%} / {t_:.3%} ({k} numbers) {name}")
