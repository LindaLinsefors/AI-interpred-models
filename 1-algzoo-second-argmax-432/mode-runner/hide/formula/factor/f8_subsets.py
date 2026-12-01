"""Step 8: exhaustive search over subsets of the correction parts (each one parameter, or none for the network
decays), on top of the 5-parameter start  y = a Mp+ + [b + kap cos(42.75 deg (e - e0))] S+  (diagonal:
[c + kap cos(...)] Mp+).  Fit seed 3, choose on validation seed 4.  Prints the Pareto front (best validation error
for each number of parameters) and the top models per k.
Run:  python -B f8_subsets.py > f8_subsets.txt      (about 3 min on 20 processes)
"""
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_f import CACHE  # noqa: E402

PARTS = {
    "dA": dict(dA="dA"),                       # A x (1 - dA) when the maximum is one step old
    "b_b": dict(b_b="b_b"),                    # own level of B, before
    "jump_a": dict(jump_a="jump_a"),           # B + jump, after, m >= 2
    "jump_b": dict(jump_b="jump_b"),           # B + jump, before, m >= 2
    "one": dict(one_a="one", one_b="one"),     # B + one at e = 1 (after and before)
    "kapR": dict(kap_a="kapR"),                # own clock amplitude, after
    "kapD": dict(kap_d="kapD"),                # own clock amplitude, diagonal
    "e0d": dict(e0_d="e0d"),                   # own phase, diagonal
    "e0r": dict(e0_a="e0r"),                   # own phase, after
    "lam": dict(lam="lam"),                    # clock acts on S+ - lam Mp+
    "y1_a": dict(y1_a="y1_a"),                 # after, m = 1 vs m = 0 (factor)
}
TOGGLES = {"rho": dict(rho="rho"), "rhoA": dict(rhoA="rhoA")}   # network decay 0.9735, no parameter
FIXED = dict(om=42.75, rho=0.9735, rhoA=0.9735)
BASE = dict(a="a", b_a="b", b_b="b", c="c", kap_d="kap", kap_a="kap", kap_b="kap", e0_d="e0", e0_a="e0", e0_b="e0")
STATS = CACHE / "f8_stats.npz"
_S = {}


def init():
    z = np.load(STATS)
    for key in ("fit", "val"):
        _S[key] = {k[len(key) + 1:]: z[k] for k in z.files if k.startswith(key + "_")}


def job(combo):
    from builder import make
    from cstats import left
    from models import run
    parts, toggles = combo
    spec = dict(BASE)
    for p in parts:
        spec.update(PARTS[p])
    for t in toggles:
        spec.update(TOGGLES[t])
    mdl = make("+".join(parts + toggles), spec, fixed=FIXED, init=dict(e0=2.8, kap=1.6))
    best = None
    for e0 in (2.8,):
        r = run(mdl, _S["fit"], _S["val"], None, show=False)
        if best is None or r["val"] < best["val"]:
            best = r
    return parts, toggles, best["k"], best["val"], best["fit"], list(best["th"]), mdl.names


if __name__ == "__main__":
    from common_f import load
    from cstats import stats
    t0 = time.time()
    if not STATS.exists():
        d3, d4 = load()
        S3, S4 = stats(d3), stats(d4)
        np.savez(STATS, **{f"fit_{k}": v for k, v in S3.items()}, **{f"val_{k}": v for k, v in S4.items()})
    names = list(PARTS)
    combos = [(tuple(p for p, on in zip(names, mask) if on), tuple(t for t, on in zip(TOGGLES, tm) if on))
              for mask in itertools.product((0, 1), repeat=len(names)) for tm in itertools.product((0, 1), repeat=len(TOGGLES))]
    with Pool(20, initializer=init) as pool:
        res = pool.map(job, combos, chunksize=8)
    print(f"{len(res)} models fitted in {time.time() - t0:.0f} s; variance left on validation (seed 4)")
    by_k = {}
    for r in res:
        by_k.setdefault(r[2], []).append(r)
    print("\nPareto front: best model for each number of fitted parameters (om = 42.75, decays 0.9735 not counted)")
    best_so_far = 1.0
    for k in sorted(by_k):
        rs = sorted(by_k[k], key=lambda r: r[3])
        top = rs[0]
        flag = " *" if top[3] < best_so_far else ""
        best_so_far = min(best_so_far, top[3])
        print(f"  k={k:2d}: val {top[3]:.4%}{flag}   parts: {'+'.join(top[0]) or '-'}   toggles: {'+'.join(top[1]) or '-'}")
        print(f"         " + ", ".join(f"{n}={v:.4g}" for n, v in zip(top[6], top[5])))
        for r in rs[1:4]:
            print(f"         next: val {r[3]:.4%}  {'+'.join(r[0]) or '-'} | {'+'.join(r[1]) or '-'}")
    print("\neffect of each part: mean change of the validation error when it is added (over all other combinations)")
    lookup = {(r[0], r[1]): r[3] for r in res}
    for p in names:
        diffs = [lookup[(tuple(q for q in names if q in r[0] or q == p), r[1])] - r[3] for r in res if p not in r[0]]
        print(f"  {p:7s}: mean {np.mean(diffs) * 100:+.3f} points, median {np.median(diffs) * 100:+.3f}, best case {np.min(diffs) * 100:+.3f}")
    for t in TOGGLES:
        diffs = [lookup[(r[0], tuple(q for q in TOGGLES if q in r[1] or q == t))] - r[3] for r in res if t not in r[1]]
        print(f"  {t:7s}: mean {np.mean(diffs) * 100:+.3f} points, median {np.median(diffs) * 100:+.3f}, best case {np.min(diffs) * 100:+.3f}")
