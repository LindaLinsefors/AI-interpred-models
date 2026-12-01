"""(e) Smaller checks of formula.md (reviewer).

1. Section 4: best function of the two values (bench groups 'vals'), and the single formula 1.77 Mp+ + 5.31 S+.
2. Section 1 item 5 / 5.1 'the decay': after the pair is complete, does the coordinate only decay by 0.9735?
   On natural sequences, steps t whose pair (positions of M_(t-1)... here of the top two of x_0..x_t) is the same as at
   t - 1 and at least three steps old at t: residual y_t - 0.9735 y_(t-1), as a share of Var(y), split by whether x_t
   is a contender (x_t > 0.7 S_t).
3. Share of the states in each configuration and with S_t > 0.2 (the scale-free subset).

Run:  python -B sc_misc.py > sc_misc.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_lib import VAR_Y, bench, lack     # noqa: E402
from common import ORD, run, running_stats, w     # noqa: E402
from modes import LEFT     # noqa: E402

b = bench()
P = lambda a: np.maximum(a, 0)
print(f"1. best function of the two values (bench, groups 'vals'): {b['v_vals'].mean() / VAR_Y['normal']:.2%} left")
f = 1.77 * P(b["Mp"]) + 5.31 * P(b["S"])
print(f"   single formula 1.77 Mp+ + 5.31 S+: {(b['v_ages'].mean() + lack(f, b).mean()) / VAR_Y['normal']:.2%} left (against the"
      f" best of the four quantities); against the best of the two values: {(b['v_vals'].mean() + lack(f, b, 'vals').mean()) / VAR_Y['normal']:.2%}")
A = np.column_stack([P(b["Mp"]), P(b["S"])])
c = np.linalg.lstsq(A, b["y"], rcond=None)[0]
print(f"   (least squares on the bench states themselves: {np.round(c, 3)})")

L = np.real(LEFT["runner"]) / w[4]
x = np.random.default_rng(31).standard_normal((300_000, 10))
H = run(x)
y = H[:, :, ORD] @ L
st = running_stats(x)
print("\n2. steps t whose top two inputs (by position) are the same as at t - 1, with the newer of them at least 3 steps old at t")
rows = []
for t in range(3, 10):
    same = (st["p1"][:, t] == st["p1"][:, t - 1]) & (st["p2"][:, t] == st["p2"][:, t - 1])
    a_new = t - np.maximum(st["p1"][:, t], st["p2"][:, t])
    k = same & (a_new >= 3)
    rows.append(dict(r=y[k, t] - 0.9735 * y[k, t - 1], y=y[k, t], yp=y[k, t - 1], x=x[k, t], S=st["M2"][k, t]))
R = {key: np.concatenate([q[key] for q in rows]) for key in rows[0]}
cont = R["x"] > 0.7 * R["S"]
print(f"   {len(R['r']):,} steps; mean residual {R['r'].mean():.3f}, sd {R['r'].std():.3f}; mean y {R['y'].mean():.2f};"
      f" residual variance / Var(y) = {R['r'].var() / VAR_Y['normal']:.2%}")
print(f"   x_t > 0.7 S_t (possible contender, {cont.mean():.0%} of these steps): mean residual {R['r'][cont].mean():.3f}, sd {R['r'][cont].std():.3f};"
      f"  otherwise: mean {R['r'][~cont].mean():.3f}, sd {R['r'][~cont].std():.3f}")
rate = (R["y"] @ R["yp"]) / (R["yp"] @ R["yp"])
print(f"   least-squares rate y_t / y_(t-1) through 0: {rate:.4f}")

bb = b
cfg = {"diagonal": bb["aS"] == bb["aMp"], "after": bb["aS"] < bb["aMp"], "before": bb["aS"] > bb["aMp"]}
print("\n3. shares on the bench:", {k: f"{v.mean():.1%}" for k, v in cfg.items()}, f"; S_t > 0.2: {(bb['S'] > 0.2).mean():.1%}")
