"""Direction 1: search failures inside the lead's candidate set, on the lead's own fit Gram (seed 1).
k = 4, 5: (a) exact best pair-swap (drop any two terms, add the best pair exactly) from the lead's top 10;
(b) 4000 random starts + single swaps; (c) wider beam (width 20000, 80 extensions) from the exact k = 3 list.
Run: python -B dir1.py <case>
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fs_search import Searcher  # noqa: E402


def pair_swap(s, sub):
    best, bsub = s.rss(list(sub)), tuple(sorted(sub))
    for keep in combinations(sub, len(sub) - 2):
        keep = list(keep)
        g = s.gains(keep)
        for l in np.argsort(g)[:400]:
            if not np.isfinite(g[l]):
                break
            g2 = s.gains(keep + [int(l)])
            m = int(np.argmin(g2))
            if g2[m] < best - 1e-12 * abs(best):
                best, bsub = g2[m], tuple(sorted(keep + [int(l), m]))
    return best, bsub


def refine(s, sub):
    sub, best = list(sub), s.rss(list(sub))
    improved = True
    while improved:
        improved = False
        for pos in range(len(sub)):
            rest = sub[:pos] + sub[pos + 1:]
            g = s.gains(rest)
            l = int(np.argmin(g))
            if g[l] < best - 1e-12 * abs(best):
                sub, best, improved = rest + [l], g[l], True
    return best, tuple(sorted(sub))


if __name__ == "__main__":
    case = int(sys.argv[1])
    d = dict(np.load(HERE / "grams" / f"gram_c{case}_s1.npz"))
    s = Searcher(d["G"], d["b"], float(d["yy"]), d["gid"])
    var_n = float(d["yy"] - d["sy"] ** 2 / d["n"])
    lead = json.loads((HERE.parent / f"results_case{case}.json").read_text())
    rng = np.random.default_rng(1234 + case)
    for k in (4, 5):
        lead_best = min(r["fit"] for r in lead["k"][str(k)])
        found = {}
        for r in lead["k"][str(k)]:
            rr, sub = refine(s, r["groups"])
            rr, sub = pair_swap(s, sub)
            rr, sub = refine(s, sub)
            found[sub] = rr
        for _ in range(4000 if k == 4 else 3000):
            sub = list(rng.choice(s.ng, k, replace=False))
            try:
                rr, sub2 = refine(s, sub)
            except np.linalg.LinAlgError:
                continue
            found[sub2] = rr
        # wide beam from the lead's exact k = 3 list (top 5000 is not stored; rebuild exact k = 3 tops by beam 20000)
        g1 = s.gains([])
        lst = [(g1[i], (int(i),)) for i in np.argsort(g1)[:s.ng]]
        for kk in range(2, k + 1):
            cand = {}
            for _, sub in lst:
                g = s.gains(list(sub))
                idx = np.argpartition(g, 80)[:80]
                for l in idx:
                    if np.isfinite(g[l]):
                        cand[tuple(sorted(sub + (int(l),)))] = g[l]
            lst = sorted((v, kk2) for kk2, v in cand.items())[:20000 if kk < k else 50]
        for v, sub in lst[:50]:
            rr, sub2 = refine(s, sub)
            found[sub2] = rr
        bests = sorted((v, sub) for sub, v in found.items())[:3]
        print(f"case {case} k={k}: lead best fit {lead_best:.5%}; mine: " +
              "; ".join(f"{v / var_n:.5%} {list(sub)}" for v, sub in bests), flush=True)
