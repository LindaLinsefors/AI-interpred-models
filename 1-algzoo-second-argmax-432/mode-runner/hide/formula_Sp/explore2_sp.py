"""Exploration 2: richer variants of the mech structure for S_(t-1).  Fit seed 1, score on the test set.
Groups: after young (aSp = 1), after old (1 < aSp < aMp), before young (aMp = 1), before old (1 < aMp < aSp).
Run:  python -B explore2_sp.py > explore2_sp.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_sp import bench, data, scores     # noqa: E402

P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)
d, b = data(2_000_000, 1), bench()


def groups(q):
    after, before = q["aSp"] < q["aMp"], q["aSp"] > q["aMp"]
    return {"ay": after & (q["aSp"] == 1), "ao": after & (q["aSp"] > 1), "by": before & (q["aMp"] == 1), "bo": before & (q["aMp"] > 1)}


def design(q, e0, spec, harm2=False):
    """spec: list of tuples (set of group names, use_cos_on_S, own_A).  Terms are shared within one tuple."""
    e = np.abs(q["aSp"] - q["aMp"]).astype(float)
    dec = 0.9735 ** np.maximum(np.minimum(q["aSp"], q["aMp"]) - 2, 0)
    g = groups(q)
    Mp, Sp = dec * P(q["Mp"]), dec * P(q["Sp"])
    cols = []
    for names, use_cos in spec:
        m = np.any([g[k] for k in names], axis=0)
        cols += [Mp * m, Sp * m]
        if use_cos:
            cols.append(Sp * m * np.cos(W * (e - e0)))
            if harm2:
                cols.append(Sp * m * np.cos(2 * W * (e - e0)))
    cols.append(Sp * (e == 1))
    return np.column_stack(cols)


def run(label, spec, harm2=False):
    best = None
    for e0 in np.arange(2.0, 3.61, 0.1):
        X = design(d, e0, spec, harm2)
        c, res, *_ = np.linalg.lstsq(X, d["y"], rcond=None)
        if best is None or res[0] < best[0]:
            best = (res[0], e0, c)
    _, e0, c = best
    v, r, cf = scores(design(b, e0, spec, harm2) @ c, b)
    print(f"{label:58s} {len(c) + 1:3d} par (e0 {e0:.1f}): left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in cf.values()))
    print("     coefficients", np.round(c, 3))


run("one group (A, B, cos) + bump", [(("ay", "ao", "by", "bo"), True)])
run("young vs old", [(("ay", "by"), True), (("ao", "bo"), True)])
run("after vs before", [(("ay", "ao"), True), (("by", "bo"), True)])
run("four groups", [(("ay",), True), (("ao",), True), (("by",), True), (("bo",), True)])
run("four groups, second harmonic", [(("ay",), True), (("ao",), True), (("by",), True), (("bo",), True)], harm2=True)
run("young groups separate, old shared", [(("ay",), True), (("by",), True), (("ao", "bo"), True)])
