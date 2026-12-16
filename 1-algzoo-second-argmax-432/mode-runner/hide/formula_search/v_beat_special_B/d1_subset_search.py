"""Direction 1: search failures inside the lead's candidate set, k = 4, 5, cases 3 (1,>1), 4 (>1,0), 5 (>1,1).
Fit Gram of seed 1 (downloaded from the volume).  Moves: (a) 2-swap of the lead's top subsets (remove two terms, add the
best pair, exact), (b) randomised greedy starts + 1-swap refinement to a local optimum.
Run: python -B d1_subset_search.py <case> <n_restarts>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fs_search import Searcher  # noqa: E402


def refine(s, sub, best):
    sub = list(sub)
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


def two_swap(s, sub, best):
    sub = list(sub)
    out = (best, tuple(sorted(sub)))
    k = len(sub)
    for i in range(k):
        for j in range(i + 1, k):
            rest = [g for p, g in enumerate(sub) if p not in (i, j)]
            g1 = s.gains(rest)
            for l in np.flatnonzero(np.isfinite(g1)):
                g2 = s.gains(rest + [int(l)])
                m = int(np.argmin(g2))
                if g2[m] < out[0] - 1e-12 * abs(out[0]):
                    out = (g2[m], tuple(sorted(rest + [int(l), m])))
    return out


if __name__ == "__main__":
    case, nrs = int(sys.argv[1]), int(sys.argv[2])
    f = dict(np.load(HERE / f"gram_c{case}_s1.npz"))
    var_n = f["yy"] - f["sy"] ** 2 / f["n"]
    s = Searcher(f["G"], f["b"], f["yy"], f["gid"])
    lead = json.loads((HERE.parent / f"results_case{case}.json").read_text())["k"]
    rng = np.random.default_rng(31337 + case)
    report = {}
    for k in (4, 5):
        lead_best = min(r["fit"] for r in lead[str(k)])
        best = (np.inf, None)
        t0 = time.time()
        # (a) 2-swap from the lead's top 3 of size k, and refined extensions of its top 3 of size k-1
        starts = [tuple(r["groups"]) for r in lead[str(k)][:3]]
        for sub in starts:
            r = two_swap(s, sub, s.rss(list(sub)))
            r = refine(s, r[1], r[0])
            best = min(best, r)
        t_a = time.time() - t0
        # (b) randomised greedy starts: random first term (weighted towards good singles), greedy to k, 1-swap
        g0 = s.gains([])
        fin = np.flatnonzero(np.isfinite(g0))
        seen = {}
        for it in range(nrs):
            sub = [int(rng.choice(fin))]
            if it % 2:                                  # half: two random terms
                sub.append(int(rng.choice(fin)))
                if sub[0] == sub[1] or not np.isfinite(s.rss(sub)):
                    sub = sub[:1]
            while len(sub) < k:
                g = s.gains(sub)
                # pick among the 3 best with random choice (randomised greedy)
                idx = np.argsort(g)[:3]
                idx = idx[np.isfinite(g[idx])]
                sub.append(int(rng.choice(idx)) if rng.random() < 0.5 else int(idx[0]))
            r = refine(s, sub, s.rss(sub))
            seen[r[1]] = r[0]
            best = min(best, r)
        top = sorted(seen.items(), key=lambda x: x[1])[:5]
        report[k] = dict(lead_fit=lead_best, mine_fit=float(best[0] / var_n), mine=list(best[1]),
                         n_local_optima=len(seen), top=[(list(a), float(b / var_n)) for a, b in top],
                         t_two_swap=t_a, t_total=time.time() - t0)
        print(f"case {case} k {k}: lead fit {100*lead_best:.5f}%  mine {100*best[0]/var_n:.5f}%  {best[1]}  "
              f"({len(seen)} local optima from {nrs} restarts; {time.time()-t0:.0f} s)", flush=True)
        for a, b in top:
            print(f"     {100*b/var_n:.5f}%  {a}", flush=True)
    (HERE / f"d1_case{case}.json").write_text(json.dumps(report))
