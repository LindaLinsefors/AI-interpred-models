"""(a) Is "cos(42.75 deg (aS - aM)) explains nothing" fair?  (reviewer)

1. The skeleton of user_form.py (diagonal: c Mp+; off it: a Mp+ + B S+), with the confounds separated:
   cosine is even, so cos(w (aS - aM)) = cos(w e) off the diagonal; the 7-parameter model (d) of the report also
   modulates the diagonal.  Each term is added on its own.
2. The full formula of section 1 (decay, young step, e = 1 bump kept; all numbers refitted), with its g(e) replaced
   by the literal cos(w (aS - aM)), by the signed difference with the derived phase, or with a free phase.
Fit: 2,000,000 states of seed 1 (as user_form.py).  Scores: bench (seed 2) and the second test set (seed 5).

Run:  python -B sc_literal.py > sc_literal.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_lib import W, P, bench, bench2, data, derived, fit, predict, scores     # noqa: E402

d, b, b2 = data(2_000_000, 1), bench(), bench2()
cosw = lambda key, ph=0.0: (lambda z: np.cos(W * (z[key] - ph)))
sinw = lambda key, ph=0.0: (lambda z: np.sin(W * (z[key] - ph)))


# ---------------------------------------------------------------- 1. skeleton
def skel_cols(q, terms):
    z = derived(q)
    cols = [z["Mp"] * z["diag"], z["Mp"] * z["off"], z["S"] * z["off"]]
    for kind, f in terms:
        cols.append((z["S"] * z["off"] if kind == "off" else z["Mp"] * z["diag"]) * f(z))
    return np.column_stack(cols)


skel = {
    "(a) values only": [],
    "(b) cos(w (aS - aM)) off the diagonal": [("off", cosw("d"))],
    "(b') cos(w e) off the diagonal": [("off", cosw("e"))],
    "(c) cos, sin of w (aS - aM), off": [("off", cosw("d")), ("off", sinw("d"))],
    "(c2) (c) + cos, sin of w aM on the diagonal": [("off", cosw("d")), ("off", sinw("d")), ("diag", cosw("aM")), ("diag", sinw("aM"))],
    "(d0) cos, sin of w e, off only": [("off", cosw("e")), ("off", sinw("e"))],
    "(d) (d0) + cos, sin of w aM on the diagonal": [("off", cosw("e")), ("off", sinw("e")), ("diag", cosw("aM")), ("diag", sinw("aM"))],
    "(diag) cos, sin of w aM on the diagonal only": [("diag", cosw("aM")), ("diag", sinw("aM"))],
}
print("1. skeleton of user_form.py (diagonal c Mp+, off it a Mp+ + B S+); fit seed 1, score bench seed 2 | seed 5")
for name, terms in skel.items():
    c = np.linalg.lstsq(skel_cols(d, terms), d["y"], rcond=None)[0]
    l1, r1 = scores(skel_cols(b, terms) @ c, b)
    l2, _ = scores(skel_cols(b2, terms) @ c, b2)
    extra = ""
    if len(terms) >= 2 and terms[0][0] == "off" and terms[1][0] == "off":
        extra = f"   off-diagonal term {np.hypot(c[3], c[4]):.2f} cos(w (x - {np.degrees(np.arctan2(c[4], c[3])) / 42.75:.2f}))"
    print(f"  {name:50s} {3 + len(terms)} par: left {l1:.2%} | {l2:.2%}; scale-free {r1:.1%};  coef {np.round(c, 3)}{extra}")

# ---------------------------------------------------------------- 2. the full formula with other cosines
full = {
    "no cosine (decay, young step, e=1 bump only)": ([], []),
    "the formula: cos(w (e - 2.84)), diag cos(w (aM - 2.84))": ([cosw("e", 2.84)], [cosw("aM", 2.84)]),
    "literal: cos(w (aS - aM)) [= cos(w e)], diag cos(0) = const": ([cosw("d")], [None]),
    "literal off, diag cos(w aM)": ([cosw("d")], [cosw("aM")]),
    "cos(w e), no phase, diag cos(w (aM - 2.84))": ([cosw("e")], [cosw("aM", 2.84)]),
    "signed with the derived phase: cos(w (aS - aM - 2.84)), diag as formula": ([cosw("d", 2.84)], [cosw("aM", 2.84)]),
    "signed, mirrored phase: cos(w (aS - aM + 2.84)), diag as formula": ([cosw("d", -2.84)], [cosw("aM", 2.84)]),
    "signed, free phase (cos, sin of w (aS - aM)), diag cos, sin of w aM (shared)": ([cosw("d"), sinw("d")], [cosw("aM"), sinw("aM")]),
    "unsigned, free phase (cos, sin of w e), diag cos, sin of w aM (shared)": ([cosw("e"), sinw("e")], [cosw("aM"), sinw("aM")]),
    "signed, free phase, diag const": ([cosw("d"), sinw("d")], [None, None]),
    "unsigned, free phase, diag const": ([cosw("e"), sinw("e")], [None, None]),
    "formula's cosine off the diagonal only, diag const": ([cosw("e", 2.84)], [None]),
}
print("\n2. the formula of section 1 with its cosine replaced (all amplitudes refitted; decay 0.9735^(a_new-2)+, young step,"
      " e = 1 bump kept)")
for name, (go, gd) in full.items():
    c, names = fit(d, go, gd)
    l1, r1 = scores(predict(b, c, go, gd), b)
    l2, r2 = scores(predict(b2, c, go, gd), b2)
    txt = ", ".join(f"{n}={v:.3f}" for n, v in zip(names, c))
    if len(go) == 2:
        txt += f";  off-diagonal term {np.hypot(c[4], c[5]):.2f} cos(w (x - {np.degrees(np.arctan2(c[5], c[4])) / 42.75:.2f}))"
    print(f"  {name:78s} {len(c)} par: left {l1:.2%} | {l2:.2%}; scale-free {r1:.1%} | {r2:.1%}\n      {txt}")
