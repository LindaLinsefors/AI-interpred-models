"""k = 1 (and k = 2 greedily): best single free damped cosine A r^u cos(w u - phi) v over all value parts v and age
arguments u (incl. sums and a - 2b), screened on an (r, w) grid, refined with r, w free, scored on the test set.
Run: python -B d2_k1_dcos.py <case>
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from d2_free import age_args, fit, load, nfitted, score, screen, show  # noqa: E402

if __name__ == "__main__":
    case = int(sys.argv[1])
    qf = load("fit", case, 200_000)
    qt = load("test", case)
    us = age_args(qf)
    rs, ws = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1], list(range(0, 181, 15))
    base, th_b = [], np.zeros(0)
    for k in (1, 2):
        cand = screen(qf, base, th_b, us, rs, ws)[:4]
        best = None
        for gain, v, s, u, r, w in cand:
            T = dict(v=v, s=s, kind="dosc", u=u, p=[float(w) if w else 1.0, r], ncol=2)
            terms = base + [T]
            th, b = fit(qf, terms, free=True)
            sc = score(qf, terms, th, b)
            if best is None or sc < best[0]:
                best = (sc, terms, th, b)
        sc, terms, th, b = best
        print(f"case {case} k {k}: fit {100*sc:.4f}%  test {100*score(qt, terms, th, b):.4f}%  "
              f"[{nfitted(terms)} fitted numbers]  {show(terms, th, b)}", flush=True)
        base, th_b = terms, th
