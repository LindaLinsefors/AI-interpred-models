"""Juniper's recomputation for the review of formula_pareto_2.md (reads Runner's helpers, writes nothing there)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
FS = Path(r"c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search")
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent))
from fs_common import natural, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w           # noqa: E402
from cells_pos import collect                        # noqa: E402
from factor_pos import fit                           # noqa: E402

D = np.pi / 180

# 1. equation 2 of the draft, f_S after an overtaking and after a new runner-up
print("eq. 2: e | overtaking f_M f_S | new runner-up f_M f_S")
for e in range(1, 8):
    c = 0.88 * np.cos(42.75 * D * (e - 2.8348)); r = 0.97349 ** e
    print(e, f"| {2.28 * r:.2f} {6.71 * r * r + c:.2f} | {2.28 * r * r:.2f} {6.71 * r + c * r:.2f}")

# 2. the two-term near-ties stored by the search, if any
d = json.load(open(FS / "results_pos_case6.json"))
k2 = d["k"].get("2")
print("\nresults_pos_case6 k=2 entry keys:", list(k2.keys()) if isinstance(k2, dict) else type(k2))

# 3. bowl of the decay rate in the factorised main-case fit
stats = collect(8)
yy = sum(s[2] for s in stats.values()); sy = sum(s[4] for s in stats.values()); nn = sum(s[3] for s in stats.values())
var = yy - sy ** 2 / nn
print("\nfactorised fit, shared rate r: variance left")
for r in (0.95, 0.96, 0.965, 0.97, 0.97349, 0.98, 0.985, 0.99, 1.00):
    print(f"  r = {r}: {fit(stats, r, r)[0] / var:.3%}")
print(f"  r_M = 0.96, r_S = 0.98: {fit(stats, 0.96, 0.98)[0] / var:.3%}")
print(f"  r_M = 0.9735, r_S = 0.98: {fit(stats, 0.97349, 0.98)[0] / var:.3%};  r_M = 0.96, r_S = 0.9735: {fit(stats, 0.96, 0.97349)[0] / var:.3%}")
# the same restricted to cells with a_new >= 5 and to a_new <= 4
for lab, keep in (("a_new 2..4", lambda an: an <= 4), ("a_new 5..8", lambda an: an >= 5)):
    sub = {c: s for c, s in stats.items() if keep(min(c))}
    grid = np.round(np.arange(0.90, 1.0401, 0.005), 4)
    best = min(((fit(sub, a, b)[0], a, b) for a in grid for b in grid))
    sh = min(((fit(sub, a, a)[0], a) for a in grid))
    print(f"  cells with {lab}: best shared rate {sh[1]}, best separate r_M = {best[1]}, r_S = {best[2]}")

# 4. extra shapes for table 7 (Runner's reading_c.py, same seed, so the first rows must reproduce)
P = lambda v: np.maximum(v, 0)
SETUPS = [(3, "aS", "S", ["M", "Spp"]), (4, "aM", "S", ["M", "Spp"]), (1, "aS", "S", ["Spp", "x1"])]
NAMES = {1: "(0,>1)", 3: "(1,>1)", 4: "(>1,0)"}
X, t = natural(np.random.default_rng(12), 6_000_000)
q = quantities(X, t); y = y_final(X, W, w, np.array(ORD), L)
for c, ua, v, others in SETUPS:
    m = (q["case"] == c) & (q["S"] > 0)
    u, yc = q[ua][m], y[m]
    us = np.unique(u)
    Z = [P(q[v][m])] + [P(q[o][m]) for o in others]
    no = len(others)
    mom = {k: (np.array([[a[u == k] @ b[u == k] for b in Z] for a in Z]), np.array([a[u == k] @ yc[u == k] for a in Z])) for k in us}
    yyc = yc @ yc - yc.sum() ** 2 / len(yc)

    def left(cols):
        spec = [(1 + i, (us == k).astype(float)) for i in range(no) for k in us] + [(0, f) for f in cols]
        G = np.array([[sum(fa[j] * fb[j] * mom[k][0][ia, ib] for j, k in enumerate(us)) for ib, fb in spec] for ia, fa in spec])
        bb = np.array([sum(fa[j] * mom[k][1][ia] for j, k in enumerate(us)) for ia, fa in spec])
        beta = np.linalg.lstsq(G, bb, rcond=None)[0]
        return (yc @ yc - beta @ bb) / yyc, beta[no * len(us):]

    cosr = lambda r, wd: [r ** us * np.cos(wd * D * us), r ** us * np.sin(wd * D * us)]
    one = [np.ones(len(us))]
    print(f"\ncase {NAMES[c]}, S+ against {ua}; counts per u: " + " ".join(f"{k}:{(u == k).sum()}" for k in us))
    for lab, cols in [("table", [(us == k).astype(float) for k in us]),
                      ("clock + short clock (4)", cosr(0.951, 42.75) + cosr(0.735, 43.0)),
                      ("clock alone (2)", cosr(0.951, 42.75)),
                      ("constant alone (1)", one),
                      ("constant + undamped 42.75 cosine (3)", one + cosr(1.0, 42.75)),
                      ("constant + clock cosine 0.951 (3)", one + cosr(0.951, 42.75)),
                      ("short clock alone (2)", cosr(0.735, 43.0)),
                      ("constant + short clock (3)", one + cosr(0.735, 43.0)),
                      ("runner power + undamped cosine (3)", [0.97349 ** us] + cosr(1.0, 42.75)),
                      ("constant + undamped cosine + value at smallest u (4)", one + cosr(1.0, 42.75) + [(us == us[0]).astype(float)])]:
        v_, beta = left(cols)
        extra = ""
        if lab.startswith("constant + undamped 42.75"):
            A = np.hypot(beta[1], beta[2]); ph = np.arctan2(beta[2], beta[1]) / (42.75 * D)
            extra = f"   level {beta[0]:.2f}, amplitude {A:.2f}, phase {ph:.2f} steps"
        print(f"   {lab}: {v_:.3%}{extra}")
