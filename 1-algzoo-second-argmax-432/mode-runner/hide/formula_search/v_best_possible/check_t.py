"""Check of the t-weights of the sampler in vbp.py, without noise from drawing t.

For every natural state of a case, P(t | allowed quantities) is computed exactly (the weights of vbp.py).
Its average over the states of the case must equal P(t | case) = P(case | t) / sum_t' P(case | t'),
which is known in closed form. Also compares with the empirical frequency of t in the case.
Usage: python -B check_t.py [n natural states] [seed]
"""
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.special import ndtr
from vbp import natural, stats, NAMES

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000_000
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 123)
A, t = natural(n, rng)
d = stats(A, t)
ts = np.arange(2, 10)
p_case_t = {  # P(case | t) for t = 2..9
    "(0,1)": 1 / ((ts + 1) * ts), "(1,0)": 1 / ((ts + 1) * ts),
    "(0,>1)": (ts - 1) / ((ts + 1) * ts), "(1,>1)": (ts - 1) / ((ts + 1) * ts),
    "(>1,0)": (ts - 1) / ((ts + 1) * ts), "(>1,1)": (ts - 1) / ((ts + 1) * ts),
    "(>1,>1)": (ts - 1) * (ts - 2) / ((ts + 1) * ts)}


def weights(F, tmin, off):
    logw = np.where(ts[None] >= tmin[:, None], (ts[None] - off) * np.log(F)[:, None], -np.inf)
    p = np.exp(logw - logw.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


for ci, name in enumerate(NAMES):
    s = d["case"] == ci
    if ci == 6:
        P = weights(ndtr(d["S0"][s]), np.maximum(d["aM0"][s], d["aS0"][s]), 1)
    else:
        aM, aS = d["aM2"][s], d["aS2"][s]
        is2 = (aM == 2) & (aS == 2)
        P = weights(ndtr(d["S2"][s]), np.maximum(np.maximum(aM, aS), 3), 3)
        P[is2] = np.eye(8)[0]
    rb = P.mean(0)
    exact = p_case_t[name] / p_case_t[name].sum()
    emp = np.bincount(t[s] - 2, minlength=8) / s.sum()
    se_rb = P.std(0) / np.sqrt(s.sum())
    z_rb = (rb - exact) / se_rb
    z_emp = (emp - exact) / np.sqrt(exact * (1 - exact) / s.sum())
    print(f"{name:8s} n={s.sum():8d}  mean t: exact {ts @ exact:.4f}  RB {ts @ rb:.4f}  empirical {ts @ emp:.4f}"
          f"  | max |z| per t: RB {np.abs(z_rb[exact > 0]).max():.2f}  empirical {np.abs(z_emp[exact > 0]).max():.2f}")
