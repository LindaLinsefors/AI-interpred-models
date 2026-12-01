"""Step 3: where the 9- and 14-parameter models of step 2 lose against the free cells (validation set), and
the frequency scan.  Run:  python -B f3_where.py > f3_where.txt
"""
import numpy as np

from common_f import bench, load
from cstats import free_cells, stats
from diag_tools import show_coefs, show_excess
from models import AFTER, AMPc, DEG, DIAG, E, M_, Model, W2, run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")
y1, ya = (AMPc == 1), AFTER & (M_ <= 1)


def gk(p, k, om=42.75):
    return 1 + p["kap" + k] * np.cos(p.get("om", om) * DEG * (E - p["e0" + k]))


def F9(om_free=False):
    names = ["a", "b", "c", "kapd", "e0d", "dA", "dB", "rho", "rhoA"] + (["om"] if om_free else [])
    x0 = [1.9, 5.4, 5.7, 0.27, 2.4, 0.55, 0.21, 0.97, 0.99] + ([42.75] if om_free else [])
    return Model("F9" + (" om free" if om_free else ""), names, x0,
                 lambda p: W2(np.where(DIAG, p["c"] * gk(p, "d"), p["a"] * (1 - p["dA"] * y1) * p["rhoA"] ** np.maximum(AMPc - 2, 0)),
                              np.where(DIAG, 0, p["b"] * gk(p, "d") * (1 - p["dB"] * ya) * p["rho"] ** np.maximum(M_ - 2, 0))))


def F13(om_free=False):
    names = ["a", "b", "bb", "c", "kapd", "e0d", "kapa", "e0a", "kapb", "e0b", "dA", "dB", "rho", "rhoA"] + (["om"] if om_free else [])
    x0 = [2.0, 5.9, 5.2, 5.5, 0.36, 2.8, 0.16, 2.4, 0.3, 2.2, 0.54, 0.24, 0.98, 0.95] + ([42.75] if om_free else [])
    return Model("F13" + (" om free" if om_free else ""), names, x0,
                 lambda p: W2(np.where(DIAG, p["c"] * gk(p, "d"), p["a"] * (1 - p["dA"] * y1) * p["rhoA"] ** np.maximum(AMPc - 2, 0)),
                              np.where(DIAG, 0, np.where(AFTER, p["b"] * gk(p, "a"), p["bb"] * gk(p, "b")) * (1 - p["dB"] * ya) * p["rho"] ** np.maximum(M_ - 2, 0))))


Wf = free_cells(S3)
for mk in (F9, F13):
    mdl = mk()
    r = run(mdl, S3, S4, SB)
    W = mdl.W(r["th"])
    show_excess(W, S4, mdl.name)
    if mk is F13:
        show_coefs(W, mdl.name, Wf)
    run(mk(True), S3, S4, SB)

print("\nfrequency scan (omega fixed), validation share left")
for om in (30, 33, 36, 38, 40, 42.75, 45, 48, 52):
    out = []
    for mk in (F9, F13):
        mdl = mk()
        fn = mdl.fn
        mdl.fn = lambda p, fn=fn, om=om: fn(dict(p, om=om))
        out.append(run(mdl, S3, S4, None, show=False)["val"])
    print(f"  omega {om:5.2f}: F9 {out[0]:.4%}   F13 {out[1]:.4%}")
