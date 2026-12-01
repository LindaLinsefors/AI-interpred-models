"""Step 21: variants of the plateau model (f20): fewer parameters (diagonal level tied to a, b), plateau also on the
diagonal, decays (rho fitted, rhoA), own amplitude for after, frequency scan.
Run:  python -B f21_plateau.py > f21_plateau.txt
"""
import numpy as np

from common_f import bench, load
from cstats import CV, stats
from f12_subsets import feat3
from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model, run

d3, d4 = load()
S3, S4, SB = stats(d3, feat3), stats(d4, feat3), stats(bench(), feat3, target="m_ages")
yA, yB = (AMPc == 1).astype(float), (AFTER & (ASc <= 1)).astype(float)
aold = np.maximum(CV["aMp"], CV["aS"]).astype(float)


def mk(name, diag="own", diag_plateau=False, gA=False, rho=0.9735, rho_free=False, rhoA=False, kapR=False, om=42.75, om_free=False,
       delta=True):
    names = ["a", "b"] + (["c"] if diag == "own" else []) + ["kap", "e0"] + (["delta"] if delta else []) + (["gA"] if gA else []) \
        + (["rho"] if rho_free else []) + (["kapR"] if kapR else []) + (["om"] if om_free else [])
    x0 = dict(a=1.9, b=5.0, c=5.6, kap=0.33, e0=2.8, delta=1.0, gA=-0.06, rho=0.97, kapR=0.3, om=42.75)

    def fn(p):
        w = p.get("om", om) * DEG
        dec = p.get("rho", rho) ** np.maximum(M_ - 2, 0)
        hd = np.cos(w * ((np.maximum(E - p["e0"], 0)) if diag_plateau else (E - p["e0"])))
        ho = np.cos(w * np.maximum(E - p["e0"], 0))
        k_o = np.where(AFTER, p.get("kapR", p["kap"]), p["kap"])
        A = (p["a"] - p.get("delta", 0) * yA) * (0.9735 ** np.maximum(AMPc - 2, 0) if rhoA else 1.0)
        B = (p["b"] - p.get("delta", 0) * yB) * (1 + k_o * ho) * dec
        cdiag = {"own": p.get("c"), "a+b": p["a"] + p["b"], "b": p["b"]}[diag]
        W = np.zeros((100, 3))
        W[:, 0] = np.where(DIAG, cdiag * (1 + p["kap"] * hd), A)
        W[:, 1] = np.where(DIAG, 0, B)
        W[:, 2] = p.get("gA", 0) * aold
        return W
    return Model(name, names, [x0[n] for n in names], fn)


for kw in (dict(name="P6: plateau (a, b, c, kap, e0, delta)"),
           dict(name="P5: diagonal level c = a + b", diag="a+b"),
           dict(name="P5: diagonal level c = b", diag="b"),
           dict(name="P5: no young deficit", delta=False),
           dict(name="P6: plateau also on the diagonal", diag_plateau=True),
           dict(name="P6: no decay (rho = 1)", rho=1.0),
           dict(name="P7: rho fitted", rho_free=True),
           dict(name="P6: + rhoA = 0.9735 (A decays with aMp)", rhoA=True),
           dict(name="P7: + own amplitude for after", kapR=True),
           dict(name="P7: om fitted", om_free=True),
           dict(name="P7: + gamma max(aMp, aS)", gA=True),
           dict(name="P6: diagonal c = a + b, + gamma max(aMp, aS)", diag="a+b", gA=True),
           dict(name="P8: + gamma, + own amplitude for after", gA=True, kapR=True)):
    run(mk(**kw), S3, S4, SB)

print("\nfrequency scan, P6 (om fixed at each value)")
for om in (36, 38, 40, 41, 42, 42.75, 43.5, 44, 46, 48):
    r = run(mk("P6", om=om), S3, S4, None, show=False)
    print(f"  om = {om:5.2f} deg: val {r['val']:.4%}")
