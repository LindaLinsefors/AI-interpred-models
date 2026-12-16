"""Direction 1: search failures inside the lead's candidate set (main case), on my fit Gram (seed 41).
Random restarts with 1-swap refinement, then 2-swap refinement (replace any two terms by the best pair) of the best
distinct subsets and of the lead's top-10 subsets, for k = 4, 5, 6.
Run:  python -B search1.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vcommon import FIT, FS, TEST, gram, score, spec_columns  # noqa: E402
from fs_search import Searcher  # noqa: E402

F, V, GID = spec_columns()
G, b = gram(F, V, FIT)
S = Searcher(G, b, FIT["YY"], GID)
NORM = FIT["N"] * FIT["var"]


def refine1(sub):
    sub, best = list(sub), S.rss(list(sub))
    improved = True
    while improved:
        improved = False
        for pos in range(len(sub)):
            rest = sub[:pos] + sub[pos + 1:]
            g = S.gains(rest)
            l = int(np.argmin(g))
            if g[l] < best - 1e-12 * abs(best):
                sub, best, improved = rest + [l], g[l], True
    return best, tuple(sorted(sub))


def refine2(sub):
    best, sub = refine1(sub)
    sub = list(sub)
    improved = True
    while improved:
        improved = False
        for i in range(len(sub)):
            for j in range(i + 1, len(sub)):
                rest = [s for p, s in enumerate(sub) if p not in (i, j)]
                g1 = S.gains(rest)
                for a in np.argsort(g1)[:400]:
                    if not np.isfinite(g1[a]):
                        break
                    g = S.gains(rest + [int(a)])
                    l = int(np.argmin(g))
                    if g[l] < best - 1e-12 * abs(best):
                        best, sub, improved = g[l], rest + [int(a), l], True
                if improved:
                    break
            if improved:
                break
        if improved:
            best, sub = refine1(sub)
            sub = list(sub)
    return best, tuple(sorted(sub))


def restart(args):
    k, seed = args
    rng = np.random.default_rng(seed)
    sub = list(rng.choice(S.ng, k, replace=False))
    while not np.isfinite(S.rss(sub)) or len(set(sub)) < k:
        sub = list(rng.choice(S.ng, k, replace=False))
    return refine1(sub)


if __name__ == "__main__":
    R = json.loads((FS / "results_case6.json").read_text())["k"]
    out = {}
    with Pool(20) as pool:
        for k in (4, 5, 6):
            lead = [tuple(sorted(r["groups"])) for r in R[str(k)]]
            lead_rss = S.rss(list(lead[0]))
            res = pool.map(restart, [(k, 1000 * k + i) for i in range(600)])
            uniq = sorted(set(res))
            starts = [s for _, s in uniq[:30]] + lead
            res2 = sorted(set(pool.map(refine2, starts)))
            best_rss, best_sub = res2[0]
            Fb, Vb, _ = spec_columns(list(best_sub))
            Gb, bb = gram(Fb, Vb, FIT)
            beta = np.linalg.lstsq(Gb, bb, rcond=1e-13)[0]
            te = 100 * score(Fb, Vb, beta, TEST)
            Fl, Vl, _ = spec_columns(list(lead[0]))
            Gl, bl = gram(Fl, Vl, FIT)
            tl = 100 * score(Fl, Vl, np.linalg.lstsq(Gl, bl, rcond=1e-13)[0], TEST)
            n_hit = sum(1 for r, s in res if abs(r - uniq[0][0]) < 1e-9 * NORM)
            print(f"k={k}: lead front fit {100*lead_rss/NORM:.4f} test {tl:.4f} {lead[0]} | random 1-swap best "
                  f"{100*uniq[0][0]/NORM:.4f} ({n_hit}/600 restarts) | after 2-swap best fit {100*best_rss/NORM:.4f} "
                  f"test {te:.4f} {best_sub}", flush=True)
            for r, s in res2[:5]:
                print(f"     {100*r/NORM:.4f} {s} {[SPEC_LAB for SPEC_LAB in []]}", flush=True)
            out[k] = [(float(r), list(map(int, s))) for r, s in res2[:10]]
    (Path(__file__).resolve().parent / "search1.json").write_text(json.dumps(out))
