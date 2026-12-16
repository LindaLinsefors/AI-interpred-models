"""Juniper, second pass: level + clock cosine on every value part of three special cases; stored k = 2 near-ties."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
FS = Path(r"c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search")
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent))
from fs_common import natural, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w           # noqa: E402

D = np.pi / 180
d = json.load(open(FS / "results_pos_case6.json"))
k2 = d["k"]["2"]
print("k=2 list length", len(k2), "; first entry:", json.dumps(k2[0])[:600])
print("log entries:", [str(x)[:200] for x in d["log"][:4]])

P = lambda v: np.maximum(v, 0)
SETUPS = [(3, "aS", ["S", "M", "Spp"]), (4, "aM", ["S", "M", "Spp"]), (1, "aS", ["S", "Spp", "x1"]), (5, "aM", ["S", "M", "Spp"])]
NAMES = {1: "(0,>1)", 3: "(1,>1)", 4: "(>1,0)", 5: "(>1,1)"}
X, t = natural(np.random.default_rng(12), 6_000_000)
q = quantities(X, t); y = y_final(X, W, w, np.array(ORD), L)
for c, ua, vals in SETUPS:
    m = (q["case"] == c) & (q["S"] > 0)
    u, yc = q[ua][m], y[m]
    us = np.unique(u)
    Z = [P(q[v][m]) for v in vals]
    mom = {k: (np.array([[a[u == k] @ b[u == k] for b in Z] for a in Z]), np.array([a[u == k] @ yc[u == k] for a in Z])) for k in us}
    yyc = yc @ yc - yc.sum() ** 2 / len(yc)

    def left(spec):
        G = np.array([[sum(fa[j] * fb[j] * mom[k][0][ia, ib] for j, k in enumerate(us)) for ib, fb in spec] for ia, fa in spec])
        bb = np.array([sum(fa[j] * mom[k][1][ia] for j, k in enumerate(us)) for ia, fa in spec])
        beta = np.linalg.lstsq(G, bb, rcond=None)[0]
        return (yc @ yc - beta @ bb) / yyc, beta

    tab = lambda i: [(i, (us == k).astype(float)) for k in us]
    lc = lambda i: [(i, np.ones(len(us))), (i, np.cos(42.75 * D * us)), (i, np.sin(42.75 * D * us))]
    first = lambda i: [(i, (us == us[0]).astype(float))]
    print(f"\ncase {NAMES[c]}, age argument {ua} = {us.min()}..{us.max()}, value parts {vals}")
    full, bt = left(tab(0) + tab(1) + tab(2))
    print(f"   free table on every value part ({3 * len(us)} numbers): {full:.3%}")
    for i, v in enumerate(vals):
        print(f"      table of {v}+: " + " ".join(f"{x:.2f}" for x in bt[i * len(us):(i + 1) * len(us)]))
    for lab, spec in [("level + clock cosine on every value part (9 numbers)", lc(0) + lc(1) + lc(2)),
                      ("the same + free value at the smallest age on every part (12 numbers)", lc(0) + first(0) + lc(1) + first(1) + lc(2) + first(2)),
                      ("constant on every value part (3 numbers)", [(i, np.ones(len(us))) for i in range(3)])]:
        v_, beta = left(spec)
        print(f"   {lab}: {v_:.3%}")
        if "cosine" in lab:
            step = 3 if "9 numbers" in lab else 4
            for i, v in enumerate(vals):
                b = beta[i * step:(i + 1) * step]
                A = np.hypot(b[1], b[2]); ph = np.arctan2(b[2], b[1]) / (42.75 * D)
                print(f"      {v}+: level {b[0]:.2f}, amplitude {A:.2f}, phase {ph:.2f} steps" + (f", first-age value {b[3]:+.2f}" if step == 4 else ""))
