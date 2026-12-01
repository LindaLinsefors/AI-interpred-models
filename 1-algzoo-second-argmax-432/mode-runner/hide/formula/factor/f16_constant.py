"""Step 16: the constant term.  Per cell, the free intercept is -0.15 to -0.7 and grows in size with the age of the
older of the two inputs, a_old = max(aMp, aS) (t >= a_old, so more hidden inputs; negative inputs drive the neurons
with negative input weights, so they add a value-independent part).  Replace the constant by gamma a_old, or
gamma0 + gamma1 a_old, on top of the 7- and 12-parameter models.
Run:  python -B f16_constant.py > f16_constant.txt
"""
import numpy as np

from common_f import bench, load
from cstats import CV, stats
from f12_subsets import feat3
from f14_subsets import build
from models import Model, run

d3, d4 = load()
b = bench()
S3, S4, SB = stats(d3, feat3), stats(d4, feat3), stats(b, feat3, target="m_ages")
AOLD = np.maximum(CV["aMp"], CV["aS"]).astype(float)

for parts in (("one",), ("one", "kapR"), ("dsplit", "b_b", "one", "one_b", "kapR")):
    for toggles in (("rho",), ("rho", "rhoA")):
        base = build(parts, toggles)
        r0 = run(base, S3, S4, SB, show=False)
        withc = build(parts + ("const",), toggles)
        r1 = run(withc, S3, S4, SB, show=False)
        out = [f"{'+'.join(parts)} | {'+'.join(toggles)}: none k={r0['k']} val {r0['val']:.4%} bench {r0['bench']:.4%};"
               f"  const k={r1['k']} val {r1['val']:.4%} bench {r1['bench']:.4%}"]
        for label, extra, x0, f in (("gamma a_old", ["g1"], [-0.04], lambda p: p["g1"] * AOLD),
                                    ("gamma0 + gamma1 a_old", ["g0", "g1"], [-0.1, -0.03], lambda p: p["g0"] + p["g1"] * AOLD)):
            def fn(p, base=base, f=f):
                W = base.fn(p).copy()
                W[:, 2] = f(p)
                return W
            m = Model(label, base.names + extra, list(base.x0) + x0, fn)
            r = run(m, S3, S4, SB, show=False)
            out.append(f"     {label}: k={r['k']} val {r['val']:.4%} bench {r['bench']:.4%}  ({', '.join(f'{n}={v:.4g}' for n, v in zip(extra, r['th'][-len(extra):]))})")
        print("\n".join(out), flush=True)
