"""Step 6: the form of the correction.  (1) factor on the whole formula vs. term on S+; (2) the user's literal
cos(om (aS - aMp)) with the signed difference vs. e = |aS - aM| (aM = age of M_t); (3) network constants in place of
fitted numbers: om = 42.75 deg (main clock), rho = 0.9735 (runner eigenvalue); (4) sharing of amplitudes and phases.
Run:  python -B f6_forms.py > f6_forms.txt
"""
import numpy as np

from builder import make
from common_f import bench, load
from cstats import stats
from models import AFTER, AMPc, BEFORE, D, DEG, DIAG, E, M_, Model, W2, run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")
y1 = (AMPc == 1)

print("=== (1) factor on the whole formula vs term on S+ (both: own diagonal level c, om = 42.75) ===")
g = lambda p, x=E: 1 + p["kap"] * np.cos(42.75 * DEG * (x - p["e0"]))
run(Model("whole: (a Mp+ + b S+) g(e); diag c g(e) Mp+", ["a", "b", "c", "kap", "e0"], [1.6, 5.7, 5.6, 0.3, 2.5],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"] * g(p)), np.where(DIAG, 0, p["b"] * g(p)))), S3, S4, SB)
run(Model("S term: a Mp+ + b g(e) S+; diag c g(e) Mp+", ["a", "b", "c", "kap", "e0"], [1.6, 5.7, 5.6, 0.3, 2.5],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"]), np.where(DIAG, 0, p["b"] * g(p)))), S3, S4, SB)
run(Model("whole + dA: (a(1-dA[aMp=1]) Mp+ + b S+) g(e)", ["a", "b", "c", "kap", "e0", "dA"], [1.6, 5.7, 5.6, 0.3, 2.5, 0.5],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"] * (1 - p["dA"] * y1) * g(p)), np.where(DIAG, 0, p["b"] * g(p)))), S3, S4, SB)
run(Model("S term + dA: a(1-dA[aMp=1]) Mp+ + b g(e) S+", ["a", "b", "c", "kap", "e0", "dA"], [1.6, 5.7, 5.6, 0.3, 2.5, 0.5],
          lambda p: W2(np.where(DIAG, p["c"] * g(p), p["a"] * (1 - p["dA"] * y1)), np.where(DIAG, 0, p["b"] * g(p)))), S3, S4, SB)

print("\n=== (2) signed difference d = aS - aMp vs e = |aS - aM| (aM = age of M_t: 0 on the diagonal) ===")
gd = lambda p: 1 + p["kap"] * np.cos(42.75 * DEG * (D - p["e0"]))
run(Model("signed: a Mp+ + b [1 + kap cos(om (aS - aMp - e0))] S+ everywhere", ["a", "b", "kap", "e0"], [1.6, 5.7, 0.3, 2.5],
          lambda p: W2(p["a"], p["b"] * gd(p))), S3, S4, SB)
run(Model("e:      a Mp+ + b [1 + kap cos(om (e - e0))] S+ everywhere", ["a", "b", "kap", "e0"], [1.6, 5.7, 0.3, 2.5],
          lambda p: W2(p["a"], p["b"] * g(p))), S3, S4, SB)
run(Model("signed, own c on diag", ["a", "b", "c", "kap", "e0"], [1.6, 5.7, 5.6, 0.3, 2.5],
          lambda p: W2(np.where(DIAG, p["c"], p["a"]), np.where(DIAG, 0, p["b"] * gd(p)))), S3, S4, SB)

print("\n=== (3)-(4) natural models: e0 shared; kap shared by diagonal and before (new-maximum events), own kap for after ===")
nat = dict(a="a", dA="dA", c="c", kap_d="kapM", kap_b="kapM", kap_a="kapR", e0_d="e0", e0_a="e0", e0_b="e0",
           b_a="b_a", b_b="b_b", jump_a="jump", one_a="one", one_b="one", rho="rho")
for label, spec, fixed in (
        ("N10: om, rho fixed (42.75, 0.9735)", dict(nat), dict(om=42.75, rho=0.9735)),
        ("N10 + rho fitted", dict(nat), dict(om=42.75)),
        ("N10 + om fitted", dict(nat, om="om"), dict(rho=0.9735)),
        ("N10 + om, rho fitted", dict(nat, om="om"), {}),
        ("N10 with own kap_b", dict(nat, kap_b="kapB"), dict(om=42.75, rho=0.9735)),
        ("N10 with own e0_d", dict(nat, e0_d="e0d"), dict(om=42.75, rho=0.9735)),
        ("N10 with own one_b", dict(nat, one_b="oneB"), dict(om=42.75, rho=0.9735)),
        ("N10 with rhoA = 0.9735", dict(nat, rhoA="rhoA"), dict(om=42.75, rho=0.9735, rhoA=0.9735)),
        ("N10 with rhoA fitted", dict(nat, rhoA="rhoA"), dict(om=42.75, rho=0.9735)),
        ("N10 + lam", dict(nat, lam="lam"), dict(om=42.75, rho=0.9735)),
        ("N9: N10 without one", {k: v for k, v in nat.items() if k not in ("one_a", "one_b")}, dict(om=42.75, rho=0.9735)),
        ("N9': N10 with one kap for all", dict(nat, kap_a="kapM"), dict(om=42.75, rho=0.9735)),
        ("N9'': N10 without jump", {k: v for k, v in nat.items() if k != "jump_a"}, dict(om=42.75, rho=0.9735)),
        ("N9''': N10 with b_a = b_b", dict(nat, b_a="b_b"), dict(om=42.75, rho=0.9735)),
):
    mdl = make(label, spec, fixed=fixed)
    st = [mdl.x0]
    if "e0" in mdl.names:
        x1 = mdl.x0.copy(); x1[mdl.names.index("e0")] = 7.0; st.append(x1)
    run(mdl, S3, S4, SB, starts=st)
