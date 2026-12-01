"""Step 9: value nonlinearity on top of the 10-parameter age model (k=10 of f8_subsets): one extra term
with a single coefficient (or one per configuration).  Candidates: a constant, S+^2/Mp+, sqrt(S+ Mp+), min(S+, 1).
Run:  python -B f9_values_on_top.py > f9_values_on_top.txt
"""
import numpy as np

from builder import make
from common_f import P, bench, load
from cstats import free_cells, left, stats
from models import AFTER, BEFORE, DIAG, Model, run

d3, d4 = load()
b = bench()
FIXED = dict(om=42.75, rho=0.9735, rhoA=0.9735)
SPEC10 = dict(a="a", b_a="b", b_b="b_b", c="c", kap_d="kap", kap_a="kapR", kap_b="kap", e0_d="e0", e0_a="e0", e0_b="e0",
              dA="dA", jump_a="jump_a", one_a="one", one_b="one", rho="rho", rhoA="rhoA")
eps = 1e-3
EXTRA = {
    "1 (constant)": lambda q: np.ones(len(q["S"])),
    "S+^2/Mp+": lambda q: P(q["S"]) ** 2 / np.maximum(P(q["Mp"]), eps),
    "sqrt(S+ Mp+)": lambda q: np.sqrt(P(q["S"]) * P(q["Mp"])),
    "min(S+, 1)": lambda q: np.minimum(P(q["S"]), 1.0),
    "min(Mp+, 1)": lambda q: np.minimum(P(q["Mp"]), 1.0),
    "sqrt(S+)": lambda q: np.sqrt(P(q["S"])),
    "sqrt(Mp+)": lambda q: np.sqrt(P(q["Mp"])),
}
base = make("k10", SPEC10, fixed=FIXED, init=dict(e0=2.8, kap=1.6))
S3, S4, SB = stats(d3), stats(d4), stats(b, target="m_ages")
r = run(base, S3, S4, SB)
for name, f in EXTRA.items():
    feat = lambda q, f=f: np.column_stack([P(q["Mp"]), P(q["S"]), f(q)])
    T3, T4, TB = stats(d3, feat), stats(d4, feat), stats(b, feat, target="m_ages")
    Wf = free_cells(T3, ridge=1e-6)
    print(f"\n[{name}] free cells with this third feature: val {left(Wf, T4):.4%}, bench {left(Wf, TB):.4%}")
    for scope in ("global", "per configuration"):
        names = base.names + (["g"] if scope == "global" else ["gd", "ga", "gb"])
        x0 = list(r["th"]) + ([0.0] if scope == "global" else [0.0, 0.0, 0.0])

        def fn(p, scope=scope):
            W = base.fn(p)
            if scope == "global":
                g3 = np.full(100, p["g"])
            else:
                g3 = np.where(DIAG, p["gd"], np.where(AFTER, p["ga"], p["gb"]))
            return np.column_stack([W, g3])
        run(Model(f"k10 + {name} ({scope})", names, x0, fn), T3, T4, TB)
