"""Final numbers: the formulas of cand_mech.py on the bench (fdata.bench(), seed 2) with fdata.report, and on the
lead's second test set (bench_normal_seed5.npz).  For reference also the values-only fit (3 parameters, seed 3) and
the 5-parameter variant with the launch rule g(1) = 1 (from the weights) instead of the bump at e = 1."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fdata import VAR_Y, bench, lack, report    # noqa: E402
import cand_mech as cm                          # noqa: E402

P = lambda v: np.maximum(v, 0)


def launch5(q):
    """Variant of mech5: g(1) = 1 at e = 1 (neuron 4's launch write = 0.993 of the clock write's peak, from the
    weights), no bump; the pulse step also on the diagonal.  Fitted on seed 3 (mech/m14_shape.py)."""
    p = dict(a=1.925, b=5.011, ad=5.624, G=1.584, d=1.155)
    aM, aS = np.asarray(q["aMp"]), np.asarray(q["aS"])
    diag, after = aS == aM, aS < aM
    e = np.where(diag, aM, np.abs(aS - aM)).astype(float)
    m = np.where(diag, 0, np.minimum(aS, aM)).astype(float)
    g = np.where(e == 1, 1.0, np.cos(np.radians(cm.OMEGA * (e - 1) - cm.PSI)))
    dec = cm.LAM ** np.maximum(m - 2, 0)
    young = p["d"] * ((aM == 1) * P(q["Mp"]) + (after & (aS <= 1)) * P(q["S"]))
    return np.where(diag, (p["ad"] + p["G"] * g) * P(q["Mp"]), dec * (p["a"] * P(q["Mp"]) + (p["b"] + p["G"] * g) * P(q["S"]))) - young


def values3(q):
    diag = np.asarray(q["aS"]) == np.asarray(q["aMp"])
    return np.where(diag, 6.165 * P(q["Mp"]), 1.631 * P(q["Mp"]) + 5.673 * P(q["S"]))


b = bench()
f5 = HERE.parent / "bench_normal_seed5.npz"
b5 = dict(np.load(f5)) if f5.exists() else None
cands = {"values only (3 parameters; m1_cells.py)": (3, values3), "mech5, launch variant g(1) = 1": (5, launch5)}
cands.update(cm.FORMULAS)
for name, (npar, fn) in cands.items():
    q = {k: b[k] for k in ("Mp", "S", "aMp", "aS")}
    report(np.asarray(fn(q), float), b, f"{name}  ({npar} parameters), bench seed 2")
    if b5 is not None:
        q5 = {k: b5[k] for k in ("Mp", "S", "aMp", "aS")}
        L = lack(np.asarray(fn(q5), float), b5)
        print(f"  second test set (seed 5): variance left {(b5['v_ages'].mean() + L.mean()) / VAR_Y['normal']:.2%}"
              f"  (best possible {b5['v_ages'].mean() / VAR_Y['normal']:.2%})")
