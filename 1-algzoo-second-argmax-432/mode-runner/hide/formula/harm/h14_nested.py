"""Nested family H5 c H7 c H11 c H(11 + j): fixed cores, extended by forward selection with swaps among the added terms
(dictionary and settings of h12, angle 42.75 deg e).  Validation left per size, against the unconstrained front of h12."""
import sys

import numpy as np

sys.argv = [sys.argv[0], "w"]
exec(open(__file__.replace("h14_nested.py", "h12_beam.py"), encoding="utf-8").read().split('print(f"{len(names)} terms')[0])

ix = {n: i for i, n in enumerate(names)}
H5 = ["M*1*[nd]", "M*J*[nd]", "S*1*[all]", "S*1*[Y]", "S*s1*[all]"]
H7 = H5 + ["S*c1*[all]", "M*E1*[nd]"]
H11 = H7 + ["S*1*[before]", "S*c1*[m2]", "S*s1*[after]", "S*E1*[young]"]


def vleft(sel):
    r, th = rss(sel)
    key = tuple(sorted(sel))
    th = rss(list(key))[1]
    return (yyv - 2 * th @ rv[list(key)] + th @ Gv[np.ix_(key, key)] @ th) / nv / VAR_Y, th, key


for lab, core in (("H5", H5), ("H7", H7), ("H11", H11)):
    v, th, key = vleft([ix[n] for n in core])
    print(f"{lab:4s} {len(core):2d} terms  validation left {v:.4%}  " + "  ".join(f"{names[j]}={t:+.3f}" for j, t in zip(key, th)))
sel, added = [ix[n] for n in H11], []
for k in range(12, 21):
    best = min((rss(sel + added + [j])[0], j) for j in range(len(names)) if j not in sel + added)
    added.append(best[1])
    improved = True
    while improved:                                                   # swaps among the added terms
        improved, cur = False, rss(sel + added)[0]
        for i in range(len(added)):
            for j in range(len(names)):
                if j in sel + added:
                    continue
                trial = added[:i] + [j] + added[i + 1:]
                r = rss(sel + trial)[0]
                if r < cur - 1e-9 * cur:
                    added, cur, improved = trial, r, True
    v, th, key = vleft(sel + added)
    print(f"H{k:<3d} {k:2d} terms  validation left {v:.4%}  added: " + ", ".join(names[j] for j in added))
