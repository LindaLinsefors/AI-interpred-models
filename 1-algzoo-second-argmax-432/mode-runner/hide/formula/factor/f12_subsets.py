"""Step 12: exhaustive search as in f8_subsets, with two more parts: an own e = 1 value for before (one_b on top of
the shared one) and a constant term (not scale-free: E[y | q] is not homogeneous, because the hidden inputs have a
fixed scale).  Features (Mp+, S+, 1).  Fit seed 3, choose on validation seed 4.
Run:  python -B f12_subsets.py > f12_subsets.txt      (about 4 min on 20 processes)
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
from common_f import CACHE, P  # noqa: E402

PARTS = ["dA", "b_b", "jump_a", "jump_b", "one", "one_b", "kapR", "kapD", "e0d", "e0r", "lam", "y1_a", "const"]
STATS = CACHE / "f12_stats.npz"
_S = {}


def feat3(q):
    return np.column_stack([P(q["Mp"]), P(q["S"]), np.ones(len(q["S"]))])


def init():
    z = np.load(STATS)
    for key in ("fit", "val"):
        _S[key] = {k[len(key) + 1:]: z[k] for k in z.files if k.startswith(key + "_")}


def build(parts, toggles):
    """Model of cell coefficients (100, 3) for the features Mp+, S+, 1."""
    from models import AFTER, AMPc, DEG, DIAG, E, M_, Model
    on = set(parts)
    names = ["a", "b", "c", "kap", "e0"]
    x0 = [1.9, 4.5, 5.5, 1.6, 2.8]
    for p, v in (("dA", 0.5), ("b_b", 4.9), ("jump_a", 1.3), ("jump_b", 0.0), ("one", 1.0), ("one_b", 0.3), ("kapR", 1.2),
                 ("kapD", 1.9), ("e0d", 2.8), ("e0r", 2.8), ("lam", 0.07), ("y1_a", 0.0), ("const", 0.0)):
        if p in on:
            names.append(p); x0.append(v)
    rho = 0.9735 if "rho" in toggles else 1.0
    rhoA = 0.9735 if "rhoA" in toggles else 1.0
    om = 42.75 * DEG
    one = ((E == 1) & ~DIAG).astype(float)

    def fn(p):
        g = lambda key: p.get(key, 0.0)
        h = lambda e0: np.cos(om * (E - e0))
        hd, ha, hb = h(p.get("e0d", p["e0"])), h(p.get("e0r", p["e0"])), h(p["e0"])
        kd, ka, kb = p.get("kapD", p["kap"]), p.get("kapR", p["kap"]), p["kap"]
        dec = rho ** np.maximum(M_ - 2, 0)
        Ba = (p["b"] + g("jump_a") * (M_ >= 2) + ka * ha + g("one") * one) * (1 + g("y1_a") * (M_ == 1) * AFTER) * dec
        Bb = (p.get("b_b", p["b"]) + g("jump_b") * (M_ >= 2) + kb * hb + (g("one") + g("one_b")) * one) * dec
        clock = np.where(AFTER, ka * ha, kb * hb) * dec
        A = p["a"] * (1 - g("dA") * (AMPc == 1)) * rhoA ** np.maximum(AMPc - 2, 0) - g("lam") * clock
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
    from common_f import load
    from cstats import stats
    t0 = time.time()
    if not STATS.exists():
        d3, d4 = load()
        S3, S4 = stats(d3, feat3), stats(d4, feat3)
        np.savez(STATS, **{f"fit_{k}": v for k, v in S3.items()}, **{f"val_{k}": v for k, v in S4.items()})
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
    by_k = {}
    for r in res:
        by_k.setdefault(r[2], []).append(r)
    print("\nPareto front (om = 42.75 and the decays 0.9735 are network constants, not counted)")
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
    print("\nbest homogeneous models (no constant) per k")
    for k in sorted(by_k):
        rs = sorted([r for r in by_k[k] if "const" not in r[0]], key=lambda r: r[3])
        if rs:
            print(f"  k={k:2d}: val {rs[0][3]:.4%}   {'+'.join(rs[0][0]) or '-'} | {'+'.join(rs[0][1]) or '-'}")
