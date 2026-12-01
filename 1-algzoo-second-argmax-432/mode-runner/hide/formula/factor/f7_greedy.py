"""Step 7: greedy forward selection of the age-correction parts, starting from
    y = a Mp+ + [b + kap cos(om (e - e0))] S+  (diagonal: [c + kap cos(om (e - e0))] Mp+),
with om = 42.75 deg and the decay rho = 0.9735 per step of m >= 2 (network constants, not fitted).
At each step the part that lowers the validation error most is added.  Run:  python -B f7_greedy.py > f7_greedy.txt
"""
from builder import make
from common_f import bench, load
from cstats import stats
from models import run

d3, d4 = load()
S3, S4, SB = stats(d3), stats(d4), stats(bench(), target="m_ages")

PARTS = {
    "dA (max one step old)": dict(dA="dA"),
    "b_b (own level, before)": dict(b_b="b_b"),
    "jump_a (after, m>=2)": dict(jump_a="jump_a"),
    "jump_b (before, m>=2)": dict(jump_b="jump_b"),
    "one (e=1, after and before)": dict(one_a="one", one_b="one"),
    "kapR (own amplitude, after)": dict(kap_a="kapR"),
    "kapD (own amplitude, diagonal)": dict(kap_d="kapD"),
    "e0d (own phase, diagonal)": dict(e0_d="e0d"),
    "lam (clock acts on S - lam Mp)": dict(lam="lam"),
    "rhoA = 0.9735 on A (no parameter)": dict(rhoA="rhoA"),
    "y1_a (after m = 1 vs m = 0)": dict(y1_a="y1_a"),
}
FIXED = dict(om=42.75, rho=0.9735, rhoA=0.9735)


def fit(spec, label):
    mdl = make(label, spec, fixed=FIXED)
    st = [mdl.x0]
    x1 = mdl.x0.copy(); x1[mdl.names.index("e0")] = 7.0; st.append(x1)
    return mdl, run(mdl, S3, S4, None, starts=st, show=False)


for decay in (True, False):
    spec = dict(a="a", b_a="b", b_b="b", c="c", kap_d="kap", kap_a="kap", kap_b="kap", e0_d="e0", e0_a="e0", e0_b="e0")
    if decay:
        spec["rho"] = "rho"
    print(f"\n######## start: 5 parameters, decay rho^(m-2) on B: {'0.9735' if decay else 'none'} ########")
    mdl, r = fit(spec, "start")
    print(f"start: k={r['k']}  val {r['val']:.4%}")
    used = []
    while len(used) < len(PARTS):
        best = None
        for name, part in PARTS.items():
            if name in used:
                continue
            m2, r2 = fit(dict(spec, **part), name)
            if best is None or r2["val"] < best[2]["val"]:
                best = (name, part, r2, m2)
        name, part, r2, m2 = best
        used.append(name); spec.update(part)
        par = ", ".join(f"{n}={v:.4g}" for n, v in zip(m2.names, r2["th"]))
        print(f"+ {name:36s} k={r2['k']:2d}  val {r2['val']:.4%}   [{par}]", flush=True)
