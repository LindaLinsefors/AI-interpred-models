"""Step 19: the front with the clock as a FACTOR on the S+ coefficient (f18: better than an additive term):
    A = (a - delta [aMp = 1]) rhoA^(aMp-2)+ - lam (clock part of B)
    after:  B = (b - dB [aS <= 1] + eta [e = 1]) (1 + kR cos(42.75 deg (e - e0r))) rho^(m-2)+
    before: B = (b_b + jb [aMp >= 2] + (eta + eta_b) [e = 1]) (1 + k cos(42.75 deg (e - e0))) rho^(m-2)+
    diag:   y = c (1 + kD cos(42.75 deg (aMp - e0d))) Mp+
    plus an optional value-independent term (constant and/or gamma max(aMp, aS)).
Shared by default: dB = delta, b_b = b, kR = kD = k, e0r = e0d = e0, eta_b = 0, jb = 0, lam = 0.
Fit seed 3, choose on validation seed 4.  Run:  python -B f19_front_factor.py > f19_front_factor.txt  (about 2 min)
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

PARTS = ["dsplit", "b_b", "jump_b", "one", "one_b", "kapR", "kapD", "e0d", "e0r", "lam"]
OFFSETS = {"none": (), "const": ("const",), "gA": ("gA",), "const+gA": ("const", "gA")}
_S = {}


def init():
    z = np.load(STATS)
    for key in ("fit", "val"):
        _S[key] = {k[len(key) + 1:]: z[k] for k in z.files if k.startswith(key + "_")}


def build(parts, toggles, offset):
    from cstats import CV
    from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model
    on = set(parts) | set(OFFSETS[offset])
    names = ["a", "b", "c", "kap", "e0", "delta"]
    x0 = [1.9, 5.0, 5.6, 0.33, 2.8, 1.1]
    for p, v in (("dsplit", 1.1), ("b_b", 5.0), ("jump_b", 0.0), ("one", 1.0), ("one_b", 0.3), ("kapR", 0.3),
                 ("kapD", 0.33), ("e0d", 2.8), ("e0r", 2.8), ("lam", 0.07), ("const", 0.0), ("gA", -0.05)):
        if p in on:
            names.append(p); x0.append(v)
    rho = 0.9735 if "rho" in toggles else 1.0
    rhoA = 0.9735 if "rhoA" in toggles else 1.0
    om = 42.75 * DEG
    one = ((E == 1) & ~DIAG).astype(float)
    yA, yB = (AMPc == 1).astype(float), (AFTER & (ASc <= 1)).astype(float)
    aold = np.maximum(CV["aMp"], CV["aS"]).astype(float)

    def fn(p):
        g = lambda key: p.get(key, 0.0)
        h = lambda e0: np.cos(om * (E - e0))
        fd = 1 + p.get("kapD", p["kap"]) * h(p.get("e0d", p["e0"]))
        fa = p.get("kapR", p["kap"]) * h(p.get("e0r", p["e0"]))
        fb = p["kap"] * h(p["e0"])
        dec = rho ** np.maximum(M_ - 2, 0)
        Ba0 = p["b"] - p.get("dsplit", p["delta"]) * yB + g("one") * one
        Bb0 = p.get("b_b", p["b"]) + g("jump_b") * (M_ >= 2) + (g("one") + g("one_b")) * one
        Ba, Bb = Ba0 * (1 + fa) * dec, Bb0 * (1 + fb) * dec
        clock = np.where(AFTER, Ba0 * fa, Bb0 * fb) * dec
        A = (p["a"] - p["delta"] * yA) * rhoA ** np.maximum(AMPc - 2, 0) - g("lam") * clock
        W = np.zeros((100, 3))
        W[:, 0] = np.where(DIAG, p["c"] * fd, A)
        W[:, 1] = np.where(DIAG, 0.0, np.where(AFTER, Ba, Bb))
        W[:, 2] = g("const") + g("gA") * aold
        return W
    return Model("+".join(parts) + " | " + "+".join(toggles) + " | " + offset, names, x0, fn)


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
        print(f"\nPareto front, clock as a factor on the S+ coefficient, {label}")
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
