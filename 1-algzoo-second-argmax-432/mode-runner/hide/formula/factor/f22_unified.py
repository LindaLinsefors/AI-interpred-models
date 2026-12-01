"""Step 22: the unified view suggested by P5 of f21 (diagonal coefficient = b): with M_t the current maximum,
    y = A(aM) M_t+ + B S_t+,   A = 0 at aM = 0 (x_t is a new maximum: not yet written), a - delta at aM = 1, a at aM >= 2,
    B = (b - delta [aS <= 1]) (1 + kap cos(42.75 deg phi)) rho^(m-2)+,
where on the diagonal S_t = M_{t-1}, aM = 0, e = aMp, m = 0.  In the four quantities: y = A Mp+ [aS != aMp] + B S+.
Variants: plateau phi = max(e - e0, 0) off the diagonal / everywhere / nowhere; young deficit on the diagonal too;
eta [e = 1]; gamma max(aMp, aS); own amplitude on the diagonal; own level on the diagonal.
Run:  python -B f22_unified.py > f22_unified.txt
"""
import numpy as np

from common_f import bench, load
from cstats import CV, stats
from f12_subsets import feat3
from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model, run

d3, d4 = load()
S3, S4, SB = stats(d3, feat3), stats(d4, feat3), stats(bench(), feat3, target="m_ages")
aold = np.maximum(CV["aMp"], CV["aS"]).astype(float)
one = ((E == 1) & ~DIAG).astype(float)
OM = 42.75 * DEG
DEC = 0.9735 ** np.maximum(M_ - 2, 0)


def mk(name, plateau="off", young_diag=False, eta=False, gA=False, kapD=False, cD=False):
    names = ["a", "b", "kap", "e0", "delta"] + (["one"] if eta else []) + (["gA"] if gA else []) + (["kapD"] if kapD else []) + (["cD"] if cD else [])
    x0 = dict(a=1.8, b=5.2, kap=0.3, e0=2.8, delta=1.0, one=0.5, gA=-0.06, kapD=0.3, cD=5.3)

    def fn(p):
        lin = E - p["e0"]
        pl = np.maximum(lin, 0)
        phi = {"off": np.where(DIAG, lin, pl), "all": pl, "none": lin}[plateau]
        kap = np.where(DIAG, p.get("kapD", p["kap"]), p["kap"])
        young_S = ((ASc <= 1) & (~DIAG | young_diag)).astype(float)
        level = np.where(DIAG, p.get("cD", p["b"]), p["b"])
        B = (level - p["delta"] * young_S + p.get("one", 0) * one) * (1 + kap * np.cos(OM * phi)) * DEC
        A = np.where(DIAG, 0.0, p["a"] - p["delta"] * (AMPc == 1))
        W = np.zeros((100, 3))
        W[:, 0], W[:, 1], W[:, 2] = A, B, p.get("gA", 0) * aold
        return W
    return Model(name, names, [x0[n] for n in names], fn)


for kw in (dict(name="U5: plateau off the diagonal"),
           dict(name="U5: plateau everywhere", plateau="all"),
           dict(name="U5: no plateau", plateau="none"),
           dict(name="U5: plateau off the diagonal, young deficit also on the diagonal", young_diag=True),
           dict(name="U6: no plateau, + eta [e = 1]", plateau="none", eta=True),
           dict(name="U6: + gamma max(aMp, aS)", gA=True),
           dict(name="U6: + own amplitude on the diagonal", kapD=True),
           dict(name="U6: + own level on the diagonal (= P6)", cD=True),
           dict(name="U7: + own level on the diagonal, + gamma", cD=True, gA=True),
           dict(name="U7: + eta, + gamma", eta=True, gA=True),
           dict(name="U8: + own level on the diagonal, + eta, + gamma", cD=True, eta=True, gA=True)):
    run(mk(**kw), S3, S4, SB)
