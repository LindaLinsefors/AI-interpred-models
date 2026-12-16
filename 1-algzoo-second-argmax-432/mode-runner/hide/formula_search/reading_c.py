"""Q3, Juniper's test 1 (12-10): is a freely fitted damped cosine on one value part just a sum of fixed-eigenvalue terms?

In a special case, the age argument u is how old something was when the event hit; the coefficient of one value part
is a table T(u).  Fit that value part's age dependence four ways, the other value parts kept as free tables over u:
  table      free number per u (the ceiling)
  free       A r^u cos(w (u - phi)), r and w fitted on a grid (4 numbers)
  two fixed  clock 0.951^u cos(42.75 (u - phi1)) + short clock 0.735^u cos(43.00 (u - phi2)) (4 numbers)
  fix+first  clock cosine (2 numbers) + a free number at the smallest u (diagnostic; outside Linda's no-indicator rule)
  level      a constant + an undamped clock cosine (3 numbers; Juniper's review, 12-10), with and without fix+first
States with S_t > 0, N(0,1) inputs.  Output: reading_c.txt.   Run: python -B reading_c.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import natural, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w           # noqa: E402

D = np.pi / 180
P = lambda v: np.maximum(v, 0)
# case, age argument, value part studied, other value parts (free tables)
SETUPS = [(3, "aS", "S", ["M", "Spp"]), (4, "aM", "S", ["M", "Spp"]), (1, "aS", "S", ["Spp", "x1"])]
NAMES = {1: "(0,>1)", 3: "(1,>1)", 4: "(>1,0)"}


def main():
    X, t = natural(np.random.default_rng(12), 6_000_000)
    q = quantities(X, t); y = y_final(X, W, w, np.array(ORD), L)
    out = ["states with S_t > 0, 6M natural states; variance left within the case", ""]
    for c, ua, v, others in SETUPS:
        m = (q["case"] == c) & (q["S"] > 0)
        u, yc = q[ua][m], y[m]
        us = np.unique(u)
        val = P(q[v][m])
        oth = [P(q[o][m]) for o in others]
        # all columns are (value part) x g(u), so the Gram matrix follows from per-u moments of the value parts
        Z = [val] + oth
        mom = {k: (np.array([[a[u == k] @ b[u == k] for b in Z] for a in Z]), np.array([a[u == k] @ yc[u == k] for a in Z]))
               for k in us}
        yy = yc @ yc - yc.sum() ** 2 / len(yc)
        ybar = yc.mean()

        def left(cols):
            # columns: (value index, function of u as an array over us); value 0 = studied part
            spec = [(1 + i, (us == k).astype(float)) for i in range(len(oth)) for k in us] + [(0, f) for f in cols]
            G = np.array([[sum(fa[j] * fb[j] * mom[k][0][ia, ib] for j, k in enumerate(us)) for ib, fb in spec] for ia, fa in spec])
            bb = np.array([sum(fa[j] * mom[k][1][ia] for j, k in enumerate(us)) for ia, fa in spec])
            beta = np.linalg.lstsq(G, bb, rcond=None)[0]
            rss = yc @ yc - beta @ bb
            return rss / yy, beta[len(oth) * len(us):]

        tab, Tu = left([(us == k).astype(float) for k in us])
        cosr = lambda r, wd: [r ** us * np.cos(wd * D * us), r ** us * np.sin(wd * D * us)]
        best = min(((left(cosr(r, wd))[0], r, wd) for r in np.arange(0.5, 1.21, 0.02) for wd in np.arange(0, 61, 2)))
        two = left(cosr(0.951, 42.75) + cosr(0.735, 43.0))[0]
        fixfirst = left(cosr(0.951, 42.75) + [(us == us[0]).astype(float)])[0]
        one = left(cosr(0.951, 42.75))[0]
        lev, th = left([np.ones(len(us))] + cosr(1.0, 42.75))
        levfirst = left([np.ones(len(us))] + cosr(1.0, 42.75) + [(us == us[0]).astype(float)])[0]
        amp, ph = np.hypot(th[1], th[2]), np.degrees(np.arctan2(th[2], th[1])) / 42.75
        out += [f"-- case {NAMES[c]}: {v}+ against u = {ua} ({us.min()}..{us.max()}); other value parts {others} as free tables",
                f"   table ({len(us)} numbers): {tab:.3%}",
                f"   free damped cosine (4 numbers incl. r, w): {best[0]:.3%} at r = {best[1]:.2f}, w = {best[2]:.0f} deg",
                f"   clock + short clock, fixed eigenvalues (4 numbers): {two:.3%}",
                f"   clock cosine + free value at u = {us[0]} (3 numbers): {fixfirst:.3%}",
                f"   clock cosine alone (2 numbers): {one:.3%}",
                f"   level + undamped clock cosine (3 numbers; Juniper 12-10): {lev:.3%}; L = {th[0]:.2f}, A = {amp:.2f}, phase {ph:.2f} steps",
                f"   the same + free value at u = {us[0]} (4 numbers): {levfirst:.3%}",
                "   T(u): " + " ".join(f"{k}:{x:.2f}" for k, x in zip(us, Tu))]
    (HERE / "reading_c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
