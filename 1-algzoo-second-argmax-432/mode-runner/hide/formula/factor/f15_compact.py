"""Step 15: the compact end of the front with the shared young deficit delta, and what the data say about the
network constants there (frequency om, decay rho fitted instead of fixed).
Run:  python -B f15_compact.py > f15_compact.txt
"""
import numpy as np

from common_f import bench, load
from cstats import stats
from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model, W2, run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")
one = ((E == 1) & ~DIAG).astype(float)
yA, yB = (AMPc == 1).astype(float), (AFTER & (ASc <= 1)).astype(float)


def mk(name, shared_diag=False, use_one=False, om_free=False, rho_free=False, delta=True, rho=0.9735):
    names = ["a", "b"] + ([] if shared_diag else ["c"]) + ["kap", "e0"] + (["delta"] if delta else []) + (["one"] if use_one else []) \
        + (["om"] if om_free else []) + (["rho"] if rho_free else [])
    x0 = {"a": 1.9, "b": 5.0, "c": 5.6, "kap": 1.5, "e0": 2.8, "delta": 1.1, "one": 1.1, "om": 42.75, "rho": 0.97}

    def fn(p):
        h = np.cos(p.get("om", 42.75) * DEG * (E - p["e0"]))
        dec = p.get("rho", rho) ** np.maximum(M_ - 2, 0)
        A = p["a"] - p.get("delta", 0) * yA
        B = (p["b"] - p.get("delta", 0) * yB + p["kap"] * h + p.get("one", 0) * one) * dec
        diag = (p["a"] + p["b"] + p["kap"] * h) if shared_diag else (p["c"] + p["kap"] * h)
        return W2(np.where(DIAG, diag, A), np.where(DIAG, 0, B))
    return Model(name, names, [x0[n] for n in names], fn)


for args in (dict(name="k4: a Mp+ + (b + kap cos) S+ everywhere, no decay", shared_diag=True, delta=False, rho=1.0),
             dict(name="k5: + own diagonal level c, no decay", delta=False, rho=1.0),
             dict(name="k5: shared diagonal, + delta", shared_diag=True),
             dict(name="k6: own c, + delta"),
             dict(name="k6: own c, + delta, no decay", rho=1.0),
             dict(name="k7: + one"),
             dict(name="k7: + one, no decay", rho=1.0),
             dict(name="k8: k7 with om fitted", use_one=True, om_free=True),
             dict(name="k8: k7 with rho fitted", use_one=True, rho_free=True),
             dict(name="k9: k7 with om and rho fitted", use_one=True, om_free=True, rho_free=True)):
    if args["name"].startswith("k7"):
        args["use_one"] = True
    run(mk(**args), S3, S4, SB)

print("\nfrequency scan for the k=7 model (om fixed at each value)")
for om in (36, 38, 40, 41, 42, 42.75, 43.5, 44, 46, 48):
    m = mk("k7", use_one=True)
    fn = m.fn
    m.fn = lambda p, fn=fn, om=om: fn(dict(p, om=om))
    r = run(m, S3, S4, None, show=False)
    print(f"  om = {om:5.2f} deg: val {r['val']:.4%}   e0 = {r['th'][m.names.index('e0')]:.3f}")
