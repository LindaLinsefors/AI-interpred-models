"""Step 17: the final front.  Same family as f14_subsets, with the value-independent term chosen among: none,
a constant, gamma max(aMp, aS), or both.  Fit seed 3, choose on validation seed 4; the bench is not used here.
Run:  python -B f17_front.py > f17_front.txt      (about 3 min on 20 processes)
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
from f12_subsets import STATS  # noqa: E402

PARTS = ["dsplit", "b_b", "jump_b", "one", "one_b", "kapR", "kapD", "e0d", "e0r", "lam", "y1_a"]
OFFSETS = {"none": (), "const": ("const",), "gA": ("gA",), "const+gA": ("const", "gA")}
_S = {}


def init():
    z = np.load(STATS)
    for key in ("fit", "val"):
        _S[key] = {k[len(key) + 1:]: z[k] for k in z.files if k.startswith(key + "_")}


def build(parts, toggles, offset):
    from cstats import CV
    from f14_subsets import build as build14
    from models import Model
    base = build14(tuple(parts) + (("const",) if "const" in OFFSETS[offset] else ()), toggles)
    if "gA" not in OFFSETS[offset]:
        return base
    aold = np.maximum(CV["aMp"], CV["aS"]).astype(float)

    def fn(p):
        W = base.fn(p).copy()
        W[:, 2] = W[:, 2] + p["gA"] * aold
        return W
    return Model(base.name + " | gA", base.names + ["gA"], list(base.x0) + [-0.05], fn)


def job(combo):
    from models import run
    parts, toggles, offset = combo
    mdl = build(parts, toggles, offset)
    r = run(mdl, _S["fit"], _S["val"], None, show=False)
    return parts, toggles, offset, r["k"], r["val"], list(r["th"]), mdl.names


if __name__ == "__main__":
    t0 = time.time()
    combos = []
    for mask in itertools.product((0, 1), repeat=len(PARTS)):
        parts = tuple(p for p, m in zip(PARTS, mask) if m)
        if "one_b" in parts and "one" not in parts:
            continue
        for tm in itertools.product((0, 1), repeat=2):
            for off in OFFSETS:
                combos.append((parts, tuple(t for t, m in zip(("rho", "rhoA"), tm) if m), off))
    with Pool(20, initializer=init) as pool:
        res = pool.map(job, combos, chunksize=16)
    print(f"{len(res)} models fitted in {time.time() - t0:.0f} s; variance left on validation (seed 4)")
    for label, keep in (("all", lambda r: True), ("homogeneous (no value-independent term)", lambda r: r[2] == "none")):
        by_k = {}
        for r in res:
            if keep(r):
                by_k.setdefault(r[3], []).append(r)
        print(f"\nPareto front, {label}")
        best_so_far = 1.0
        for k in sorted(by_k):
            rs = sorted(by_k[k], key=lambda r: r[4])
            top = rs[0]
            flag = " *" if top[4] < best_so_far else ""
            best_so_far = min(best_so_far, top[4])
            print(f"  k={k:2d}: val {top[4]:.4%}{flag}   {'+'.join(top[0]) or '-'} | {'+'.join(top[1]) or '-'} | {top[2]}")
            print(f"         " + ", ".join(f"{n}={v:.4g}" for n, v in zip(top[6], top[5])))
            for r in rs[1:3]:
                print(f"         next: val {r[4]:.4%}  {'+'.join(r[0]) or '-'} | {'+'.join(r[1]) or '-'} | {r[2]}")
