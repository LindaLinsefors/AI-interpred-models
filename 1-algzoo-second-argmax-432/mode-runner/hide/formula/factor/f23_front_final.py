"""Step 23: the final front, factor form with optional plateau.  With M_t the current maximum,
    y = A Mp+ [aS != aMp] + B S+ + offset,
    A = (a - delta [aMp = 1]) rhoA^(aMp-2)+ - lam (clock part of B)
    B = (lev - dB [aS <= 1, aS != aMp] + eta [e = 1] + jb [before, aMp >= 2]) (1 + k cos(42.75 deg phi)) 0.9735^(m-2)+
    phi = max(e - e0, 0) (plateau) or e - e0;  e = |aS - aMp| off the diagonal, aMp on it;  m = min(aS, aMp) off it, 0 on it.
lev = b (after), b_b (before), c (diagonal); k = kR (after), k (before), kD (diagonal); e0 likewise.
Defaults: dB = delta, b_b = b, c = b, kR = kD = k, e0r = e0d = e0, eta = jb = lam = 0, rhoA = 1.
Fit seed 3, choose on validation seed 4.  Run:  python -B f23_front_final.py > f23_front_final.txt   (about 2 min)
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

PARTS = ["cD", "dsplit", "b_b", "jump_b", "one", "kapR", "kapD", "e0d", "e0r", "lam"]
OFFSETS = {"none": (), "const": ("const",), "gA": ("gA",), "const+gA": ("const", "gA")}
PLATEAU = ("off-diagonal", "everywhere", "none")
_S = {}


def init():
    z = np.load(STATS)
    for key in ("fit", "val"):
        _S[key] = {k[len(key) + 1:]: z[k] for k in z.files if k.startswith(key + "_")}


def build(parts, rhoA, offset, plateau):
    from cstats import CV
    from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model
    on = set(parts) | set(OFFSETS[offset])
    names = ["a", "b", "kap", "e0", "delta"]
    x0 = [1.9, 5.0, 0.3, 2.8, 1.0]
    for p, v in (("cD", 5.5), ("dsplit", 1.0), ("b_b", 5.0), ("jump_b", 0.0), ("one", 0.0), ("kapR", 0.3), ("kapD", 0.33),
                 ("e0d", 2.8), ("e0r", 2.8), ("lam", 0.05), ("const", 0.0), ("gA", -0.05)):
        if p in on:
            names.append(p); x0.append(v)
    om = 42.75 * DEG
    one = ((E == 1) & ~DIAG).astype(float)
    BEFORE = ~AFTER & ~DIAG
    yA, yB = (AMPc == 1).astype(float), (AFTER & (ASc <= 1)).astype(float)
    aold = np.maximum(CV["aMp"], CV["aS"]).astype(float)
    dec = 0.9735 ** np.maximum(M_ - 2, 0)
    decA = 0.9735 ** np.maximum(AMPc - 2, 0) if rhoA else 1.0

    def fn(p):
        g = lambda key: p.get(key, 0.0)
        e0 = np.where(DIAG, p.get("e0d", p["e0"]), np.where(AFTER, p.get("e0r", p["e0"]), p["e0"]))
        lin = E - e0
        phi = {"off-diagonal": np.where(DIAG, lin, np.maximum(lin, 0)), "everywhere": np.maximum(lin, 0), "none": lin}[plateau]
        k = np.where(DIAG, p.get("kapD", p["kap"]), np.where(AFTER, p.get("kapR", p["kap"]), p["kap"]))
        lev = np.where(DIAG, p.get("cD", p["b"]), np.where(AFTER, p["b"], p.get("b_b", p["b"])))
        B0 = lev - p.get("dsplit", p["delta"]) * yB + g("one") * one + g("jump_b") * (BEFORE & (AMPc >= 2))
        clock = B0 * k * np.cos(om * phi) * dec
        B = B0 * dec + clock
        A = np.where(DIAG, 0.0, (p["a"] - p["delta"] * yA) * decA - g("lam") * clock)
        W = np.zeros((100, 3))
        W[:, 0], W[:, 1], W[:, 2] = A, B, g("const") + g("gA") * aold
        return W
    return Model("+".join(parts) + f" | rhoA={int(rhoA)} | {offset} | plateau {plateau}", names, x0, fn)


def job(combo):
    from models import run
    mdl = build(*combo)
    r = run(mdl, _S["fit"], _S["val"], None, show=False)
    return combo, r["k"], r["val"], list(r["th"]), mdl.names


if __name__ == "__main__":
    t0 = time.time()
    combos = []
    for mask in itertools.product((0, 1), repeat=len(PARTS)):
        parts = tuple(p for p, m in zip(PARTS, mask) if m)
        for rhoA in (False, True):
            for off in OFFSETS:
                for pl in PLATEAU:
                    combos.append((parts, rhoA, off, pl))
    with Pool(20, initializer=init) as pool:
        res = pool.map(job, combos, chunksize=16)
    print(f"{len(res)} models fitted in {time.time() - t0:.0f} s; variance left on validation (seed 4)")
    for label, keep in (("all", lambda r: True), ("homogeneous (no value-independent term)", lambda r: r[0][2] == "none")):
        by_k = {}
        for r in res:
            if keep(r):
                by_k.setdefault(r[1], []).append(r)
        print(f"\nPareto front, {label}")
        best_so_far = 1.0
        for k in sorted(by_k):
            rs = sorted(by_k[k], key=lambda r: r[2])
            top = rs[0]
            flag = " *" if top[2] < best_so_far else ""
            best_so_far = min(best_so_far, top[2])
            c = top[0]
            print(f"  k={k:2d}: val {top[2]:.4%}{flag}   {'+'.join(c[0]) or '-'} | rhoA={int(c[1])} | {c[2]} | plateau {c[3]}")
            print(f"         " + ", ".join(f"{n}={v:.4g}" for n, v in zip(top[4], top[3])))
            for r in rs[1:3]:
                c = r[0]
                print(f"         next: val {r[2]:.4%}  {'+'.join(c[0]) or '-'} | rhoA={int(c[1])} | {c[2]} | plateau {c[3]}")
