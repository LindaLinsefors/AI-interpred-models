"""Step 4: which parts of the age correction pay for themselves (additive clock term on S+, shared or per configuration;
young cases as an additive jump at m >= 2; e = 1 special; A term with lam (clock acts on S - lam Mp)).
Run:  python -B f4_specs.py > f4_specs.txt
"""
import numpy as np

from builder import make
from common_f import bench, load
from cstats import stats
from models import run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")

base = dict(a="a", c="c", b_a="b", b_b="b", kap_d="kap", kap_a="kap", kap_b="kap", e0_d="e0", e0_a="e0", e0_b="e0")
specs = {
    "S5: shared clock on S+ (a, b, c, kap, e0)": dict(base),
    "S6: + dA [aMp=1]": dict(base, dA="dA"),
    "S7: + jump_a (after, m>=2)": dict(base, dA="dA", jump_a="jump"),
    "S7b: + jump shared after/before (m>=2)": dict(base, dA="dA", jump_a="jump", jump_b="jump"),
    "S8: S7 + rho": dict(base, dA="dA", jump_a="jump", rho="rho"),
    "S9: S8 + own b_b": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b"),
    "S10: S9 + own kap_d": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d"),
    "S11: S10 + own e0_d": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d"),
    "S12: S11 + own kap_b, e0_b": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d", kap_b="kap_b", e0_b="e0_b"),
    "S12w: S12 + om free": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d", kap_b="kap_b", e0_b="e0_b", om="om"),
    "S13: S12 + one_a, one_b (e = 1)": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d", kap_b="kap_b", e0_b="e0_b", one_a="one_a", one_b="one_b"),
    "S14: S13 + lam": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d", kap_b="kap_b", e0_b="e0_b", one_a="one_a", one_b="one_b", lam="lam"),
    "S15: S14 + rhoA": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d", kap_b="kap_b", e0_b="e0_b", one_a="one_a", one_b="one_b", lam="lam", rhoA="rhoA"),
    "S15w: S15 + om free": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d", kap_b="kap_b", e0_b="e0_b", one_a="one_a", one_b="one_b", lam="lam", rhoA="rhoA", om="om"),
    "S16: S15 + jump_b + y1_a": dict(base, dA="dA", jump_a="jump", rho="rho", b_b="b_b", kap_d="kap_d", e0_d="e0_d", kap_b="kap_b", e0_b="e0_b", one_a="one_a", one_b="one_b", lam="lam", rhoA="rhoA", jump_b="jump_b", y1_a="y1_a"),
}
print("variance left as a share of Var(y): fit (seed 3), validation (seed 4), bench (seed 2)")
for name, spec in specs.items():
    mdl = make(name, spec)
    starts = [mdl.x0]
    if "e0" in mdl.names:   # a second start with the phase half a period away
        x1 = mdl.x0.copy(); x1[mdl.names.index("e0")] = 7.0; starts.append(x1)
    run(mdl, S3, S4, SB, starts=starts)
