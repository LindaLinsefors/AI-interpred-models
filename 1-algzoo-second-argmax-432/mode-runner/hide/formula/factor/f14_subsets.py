"""Step 14: exhaustive search in the family with one shared 'young' deficit delta (f13): the input that arrived
last loses delta of its coefficient while it is at most one step old.  Start (6 parameters):
    A = (a - delta [aMp = 1]) rhoA^(aMp-2)+
    B = (b - delta [after, aS <= 1] + kap cos(42.75 deg (e - e0))) rho^(m-2)+          (after and before)
    diagonal: (c + kap cos(42.75 deg (aMp - e0))) Mp+
Optional parts (one parameter each): dsplit (own deficit for B), b_b, jump_b, one (e = 1 value, after and before),
one_b (extra for before), kapR, kapD, e0d, e0r, lam, y1_a, const; toggles rho, rhoA (0.9735, no parameter).
Run:  python -B f14_subsets.py > f14_subsets.txt      (about 2 min on 20 processes)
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
from f12_subsets import STATS, feat3  # noqa: E402

PARTS = ["dsplit", "b_b", "jump_b", "one", "one_b", "kapR", "kapD", "e0d", "e0r", "lam", "y1_a", "const"]
_S = {}


def init():
    z = np.load(STATS)
    for key in ("fit", "val"):
        _S[key] = {k[len(key) + 1:]: z[k] for k in z.files if k.startswith(key + "_")}


def build(parts, toggles):
    from models import AFTER, AMPc, ASc, DEG, DIAG, E, M_, Model
    on = set(parts)
    names = ["a", "b", "c", "kap", "e0", "delta"]
    x0 = [1.95, 5.2, 5.6, 1.6, 2.8, 1.2]
    for p, v in (("dsplit", 1.2), ("b_b", 5.0), ("jump_b", 0.0), ("one", 1.0), ("one_b", 0.3), ("kapR", 1.2),
                 ("kapD", 1.9), ("e0d", 2.8), ("e0r", 2.8), ("lam", 0.07), ("y1_a", 0.0), ("const", 0.0)):
        if p in on:
            names.append(p); x0.append(v)
    rho = 0.9735 if "rho" in toggles else 1.0
    rhoA = 0.9735 if "rhoA" in toggles else 1.0
    om = 42.75 * DEG
    one = ((E == 1) & ~DIAG).astype(float)
    yA, yB = (AMPc == 1).astype(float), (AFTER & (ASc <= 1)).astype(float)

    def fn(p):
        g = lambda key: p.get(key, 0.0)
        h = lambda e0: np.cos(om * (E - e0))
        hd, ha, hb = h(p.get("e0d", p["e0"])), h(p.get("e0r", p["e0"])), h(p["e0"])
        kd, ka, kb = p.get("kapD", p["kap"]), p.get("kapR", p["kap"]), p["kap"]
        dec = rho ** np.maximum(M_ - 2, 0)
        Ba = (p["b"] - p.get("dsplit", p["delta"]) * yB + ka * ha + g("one") * one) * (1 + g("y1_a") * (M_ == 1) * AFTER) * dec
        Bb = (p.get("b_b", p["b"]) + g("jump_b") * (M_ >= 2) + kb * hb + (g("one") + g("one_b")) * one) * dec
        clock = np.where(AFTER, ka * ha, kb * hb) * dec
        A = (p["a"] - p["delta"] * yA) * rhoA ** np.maximum(AMPc - 2, 0) - g("lam") * clock
        W = np.zeros((100, 3))
        W[:, 0] = np.where(DIAG, p["c"] + kd * hd, A)
        W[:, 1] = np.where(DIAG, 0.0, np.where(AFTER, Ba, Bb))
        W[:, 2] = g("const")
        return W
    return Model("+".join(parts) + " | " + "+".join(toggles), names, x0, fn)


def job(combo):
    from models import run
    parts, toggles = combo
    mdl = build(parts, toggles)
    r = run(mdl, _S["fit"], _S["val"], None, show=False)
    return parts, toggles, r["k"], r["val"], r["fit"], list(r["th"]), mdl.names


if __name__ == "__main__":
    t0 = time.time()
    combos = []
    for mask in itertools.product((0, 1), repeat=len(PARTS)):
        parts = tuple(p for p, m in zip(PARTS, mask) if m)
        if "one_b" in parts and "one" not in parts:
            continue
        for tm in itertools.product((0, 1), repeat=2):
            combos.append((parts, tuple(t for t, m in zip(("rho", "rhoA"), tm) if m)))
    with Pool(20, initializer=init) as pool:
        res = pool.map(job, combos, chunksize=16)
    print(f"{len(res)} models fitted in {time.time() - t0:.0f} s; variance left on validation (seed 4)")
    for label, keep in (("all models", lambda r: True), ("homogeneous models (no constant)", lambda r: "const" not in r[0])):
        by_k = {}
        for r in res:
            if keep(r):
                by_k.setdefault(r[2], []).append(r)
        print(f"\nPareto front, {label} (om = 42.75 and the decays 0.9735 are network constants, not counted)")
        best_so_far = 1.0
        for k in sorted(by_k):
            rs = sorted(by_k[k], key=lambda r: r[3])
            top = rs[0]
            flag = " *" if top[3] < best_so_far else ""
            best_so_far = min(best_so_far, top[3])
            print(f"  k={k:2d}: val {top[3]:.4%}{flag}   {'+'.join(top[0]) or '-'} | {'+'.join(top[1]) or '-'}")
            print(f"         " + ", ".join(f"{n}={v:.4g}" for n, v in zip(top[6], top[5])))
            for r in rs[1:3]:
                print(f"         next: val {r[3]:.4%}  {'+'.join(r[0]) or '-'} | {'+'.join(r[1]) or '-'}")
