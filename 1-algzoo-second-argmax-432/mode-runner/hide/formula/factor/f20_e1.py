"""Step 20: the e = 1 events (the two inputs arrived on consecutive steps) in the factor form.  Alternatives to the
extra coefficient eta [e = 1]: the clock factor held at its maximum for e <= e0 (plateau, no parameter), or e = 1
treated as an effective age e1 inside the cosine (one parameter).  Run:  python -B f20_e1.py > f20_e1.txt
"""
import numpy as np

from common_f import bench, load
from cstats import CV, stats
from f12_subsets import feat3
from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model, run

d3, d4 = load()
S3, S4, SB = stats(d3, feat3), stats(d4, feat3), stats(bench(), feat3, target="m_ages")
one = ((E == 1) & ~DIAG).astype(float)
yA, yB = (AMPc == 1).astype(float), (AFTER & (ASc <= 1)).astype(float)
dec = 0.9735 ** np.maximum(M_ - 2, 0)
aold = np.maximum(CV["aMp"], CV["aS"]).astype(float)
OM = 42.75 * DEG


def mk(name, mode, gA=False):
    names = ["a", "b", "c", "kap", "e0", "delta"] + {"eta": ["one"], "plateau": [], "e1": ["e1"], "none": []}[mode] + (["gA"] if gA else [])
    x0 = dict(a=1.9, b=5.0, c=5.6, kap=0.33, e0=2.8, delta=1.1, one=1.0, e1=2.5, gA=-0.06)

    def fn(p):
        hd = np.cos(OM * (E - p["e0"]))
        if mode == "plateau":
            ho = np.cos(OM * np.maximum(E - p["e0"], 0))
        elif mode == "e1":
            ho = np.cos(OM * (np.where(E == 1, p["e1"], E) - p["e0"]))
        else:
            ho = hd
        B = (p["b"] - p["delta"] * yB + p.get("one", 0) * one) * (1 + p["kap"] * ho) * dec
        W = np.zeros((100, 3))
        W[:, 0] = np.where(DIAG, p["c"] * (1 + p["kap"] * hd), p["a"] - p["delta"] * yA)
        W[:, 1] = np.where(DIAG, 0, B)
        W[:, 2] = p.get("gA", 0) * aold
        return W
    return Model(name, names, [x0[n] for n in names], fn)


for gA in (False, True):
    for mode in ("none", "eta", "plateau", "e1"):
        run(mk(f"factor form, e = 1: {mode}" + (", + gamma max(aMp, aS)" if gA else ""), mode, gA), S3, S4, SB)
