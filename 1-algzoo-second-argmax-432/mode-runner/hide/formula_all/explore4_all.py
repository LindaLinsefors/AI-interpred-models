"""Exploration 4 for formula_all.md: a readable form for the event cases, phases fixed at 2.84.
  g = cos(42.75 deg (e - 2.84)), e = aMp;  gR = cos(42.75 deg (eR - 2.84)), eR = |aSp - aMp|;  N = new runner-up, R = S_(t-1).
Fit seed 1, score on the test set.   Run:  python -B explore4_all.py > explore4_all.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdata_all import scores     # noqa: E402
from explore_all import P, W, b, d, st_formula     # noqa: E402

NAMES = {}


def design(q, c, kind):
    e = q["aMp"].astype(float)
    eR = np.abs(q["aSp"] - q["aMp"]).astype(float)
    g, gR, one, oneR = np.cos(W * (e - 2.84)), np.cos(W * (eR - 2.84)), (e == 1) * 1.0, (eR == 1) * 1.0
    N = P(q["S"]) if c == 1 else P(q["Mp"])
    R, Mp = P(q["Sp"]), P(q["Mp"])
    cols = {"N": N, "N g": N * g, "N [e=1]": N * one, "R": R, "R g": R * g, "R [e=1]": R * one}
    if c == 1:
        cols["Mp"] = Mp
    if "gR" in kind:
        cols.update({"R gR": R * gR, "R [eR=1]": R * oneR})
    if "young" in kind:
        cols.update({"R [aSp=1]": R * (q["aSp"] == 1), "R [aSp=2]": R * (q["aSp"] == 2)})
    if "Mp bump" in kind and c == 1:
        cols["Mp [e=1]"] = Mp * one
    if "product" in kind:
        cols["R g gR"] = R * g * gR
    if "free phase" in kind:
        cols.update({"N sin": N * np.sin(W * (e - 2.84)), "R sin": R * np.sin(W * (e - 2.84))})
    NAMES[c] = list(cols)
    return np.column_stack(list(cols.values()))


def run(kind):
    f = st_formula(b).copy()
    coefs = {}
    for c in (1, 2):
        m = d["case"] == c
        coef = np.linalg.lstsq(design({k: v[m] for k, v in d.items()}, c, kind), d["y"][m], rcond=None)[0]
        coefs[c] = coef
        mb = b["case"] == c
        f[mb] = design({k: v[mb] for k, v in b.items() if np.ndim(v)}, c, kind) @ np.round(coef, 2)
    v, r, cf = scores(f, b)
    print(f"\n{kind:30s} {sum(map(len, coefs.values())):3d} par: left {v:.2%}, scale-free {r:.2%};  " + "  ".join(f"{x:.2%}" for x in cf.values()))
    for c in (1, 2):
        print(f"   case {c}: " + ", ".join(f"{n} {x:.2f}" for n, x in zip(NAMES[c], coefs[c])))


for kind in ("basic", "basic + free phase", "gR", "gR + young", "gR + young + free phase", "gR + young + Mp bump", "gR + young + Mp bump + product"):
    run(kind)
