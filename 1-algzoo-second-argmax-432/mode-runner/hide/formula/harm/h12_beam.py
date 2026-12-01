"""Pareto front by beam search (width 30) plus swaps, on the interpretable dictionary:
values S (S+, = Mp+ on the diagonal), M (Mp+); functions 1, cos a, sin a, cos 2a, sin 2a, E1 = [e = 1], J = [aMp = 1];
scopes all, nd (aS != aMp), diag, Y (aS < aMp, aS <= 1), young (off the diagonal, min(aS, aMp) <= 1), after, before,
m2 (off the diagonal, min(aS, aMp) >= 2).  Decay 0.9735^(m-2) from m = 2 on (not fitted).
argv[1]: angle a = "w" (42.75 deg e) or "phi" (clock phase law).
"""
import sys

import numpy as np

from hlib import (D_EIG, E1_, FIT_SEEDS, GROUPS, J_, PHI, VAL_SEEDS, VAR_Y, Y_, aMp, diag, e, m, stats)

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
angle = sys.argv[1] if len(sys.argv) > 1 else "phi"
ang = np.nan_to_num(PHI[np.minimum(e, 9)]) if angle == "phi" else np.radians(42.75) * e
F = {"1": np.ones(100), "c1": np.cos(ang), "s1": np.sin(ang), "c2": np.cos(2 * ang), "s2": np.sin(2 * ang), "E1": E1_, "J": J_}
nd = ~diag & (aMp > 0)
SC = {"all": aMp > 0, "nd": nd, "diag": diag, "Y": Y_ > 0, "young": nd & (m <= 1), "after": GROUPS["after m=0"] | GROUPS["after m=1"] | GROUPS["after m>=2"],
      "before": GROUPS["before m=1"] | GROUPS["before m>=2"], "m2": nd & (m >= 2)}
names, FA, FB, seen = [], [], [], set()
for v in ("M", "S"):
    for fn, f in F.items():
        for sn, s in SC.items():
            col = np.where(s & (fit["n"] > 0), f * D_EIG, 0.0)
            a = col if v == "M" else np.where(diag, col, 0.0)
            bb = np.zeros(100) if v == "M" else np.where(diag, 0.0, col)
            key = (np.round(a, 9).tobytes(), np.round(bb, 9).tobytes())
            if (np.any(a) or np.any(bb)) and key not in seen:
                seen.add(key); names.append(f"{v}*{fn}*[{sn}]"); FA.append(a); FB.append(bb)
FA, FB = np.array(FA).T, np.array(FB).T


def gram(st):
    Gm = (np.einsum("ci,cj,c->ij", FA, FA, st["mm"]) + np.einsum("ci,cj,c->ij", FA, FB, st["ms"])
          + np.einsum("ci,cj,c->ij", FB, FA, st["ms"]) + np.einsum("ci,cj,c->ij", FB, FB, st["ss"]))
    return Gm, FA.T @ st["ym"] + FB.T @ st["ys"], st["yy"].sum(), st["n"].sum()


Gf, rf, yyf, nf = gram(fit)
Gv, rv, yyv, nv = gram(val)
cache = {}


def rss(sel):
    key = tuple(sorted(sel))
    if key not in cache:
        Gs = Gf[np.ix_(key, key)]
        if np.linalg.cond(Gs) > 1e9:
            cache[key] = (np.inf, None)
        else:
            th = np.linalg.solve(Gs, rf[list(key)])
            cache[key] = (yyf - th @ rf[list(key)], th)
    return cache[key]


def swaps(sel):
    sel, cur = list(sel), rss(sel)[0]
    while True:
        best = (cur, None, None)
        for i in range(len(sel)):
            for j in range(len(names)):
                if j not in sel:
                    r = rss(sel[:i] + [j] + sel[i + 1:])[0]
                    if r < best[0] - 1e-9 * cur:
                        best = (r, i, j)
        if best[1] is None:
            return sel
        sel[best[1]], cur = best[2], best[0]


print(f"{len(names)} terms, angle {angle}")
beam, prev = [()], ()
for k in range(1, 21):
    cand = {}
    for b in beam + [prev]:                                       # beam members and the previous best, plus one term
        for j in range(len(names)):
            if j not in b:
                key = tuple(sorted(b + (j,)))
                if key not in cand:
                    cand[key] = rss(list(key))[0]
    top = sorted(cand, key=cand.get)[:30]
    refined = {tuple(sorted(swaps(list(t)))) for t in top[:10]}     # swaps from the ten best starts
    beam = sorted(set(top) | refined, key=lambda t: rss(list(t))[0])[:30]
    best = list(beam[0])
    prev = tuple(sorted(best))
    r, th = rss(best)
    key = tuple(sorted(best))
    vl = (yyv - 2 * th @ rv[list(key)] + th @ Gv[np.ix_(key, key)] @ th) / nv / VAR_Y
    print(f"k={k:2d} validation left {vl:.4%}  fit left {r / nf / VAR_Y:.4%}  " + "  ".join(f"{names[j]}={t:+.3f}" for j, t in zip(key, th)))
    sys.stdout.flush()
