"""Best subsets (restricted dictionary: interpretable scopes all, nd, diag, Y = a01, young, after, before, m2;
unsigned harmonics, E1, J; argv[3] = "phi" or "w") of the term dictionary of h04 for each size k (greedy start, then swaps until no swap helps).

Settings (argv): angle "w" (42.75 e) or "phi" (clock phase law), decays rM rS ("eig" = 0.9735 for both, the runner
eigenvalue: not fitted; "fit" = 0.96, 0.98, two fitted numbers; "1" = no decay).
Prints, per k, validation left and the terms.  Usage: python -B h05_subsets.py w eig
"""
import sys

import numpy as np

from hlib import FIT_SEEDS, GROUPS, PHI, VAL_SEEDS, VAR_Y, aMp, diag, dsg, e, m, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
angle, dec = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("w", "eig")
RESTRICT = True
rM, rS = {"eig": (0.9735, 0.9735), "fit": (0.96, 0.98), "1": (1.0, 1.0)}[dec]
ang = np.nan_to_num(PHI[np.minimum(e, 9)]) if angle == "phi" else np.radians(42.75) * e
angd = np.sign(dsg) * ang
F = {"1": np.ones(100), "c1": np.cos(ang), "s1": np.sin(ang), "c2": np.cos(2 * ang), "s2": np.sin(2 * ang),
     "s1d": np.sin(angd), "s2d": np.sin(2 * angd), "alt": (-1.0) ** e, "e1": (e == 1) * 1.0, "aMp1": (aMp == 1) * 1.0}
G = GROUPS
SC = {"diag": G["diag"], "a0": G["after m=0"], "a1": G["after m=1"], "a2": G["after m>=2"], "b1": G["before m=1"], "b2": G["before m>=2"]}
SC.update({"a01": SC["a0"] | SC["a1"], "a": SC["a0"] | SC["a1"] | SC["a2"], "b": SC["b1"] | SC["b2"], "m2": SC["a2"] | SC["b2"],
           "m1": SC["a1"] | SC["b1"], "young": SC["a0"] | SC["a1"] | SC["b1"], "nd": ~diag & (aMp > 0),
           "bd": SC["b1"] | SC["b2"] | SC["diag"], "all": aMp > 0})
SC = {k: v & (fit["n"] > 0) for k, v in SC.items() if k in ("all", "nd", "diag", "a01", "young", "a", "b", "m2")}
F = {k: v for k, v in F.items() if k not in ("s1d", "s2d", "alt")}
names, FA, FB, seen = [], [], [], set()
for v in ("M", "S"):
    dk = np.where(m >= 2, (rM if v == "M" else rS) ** (m - 2.0), 1.0)
    for fn, f in F.items():
        for sn, s in SC.items():
            col = np.where(s, f * dk, 0.0)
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


def rss(sel):
    Gs = Gf[np.ix_(sel, sel)]
    if np.linalg.cond(Gs) > 1e10:
        return np.inf, None
    th = np.linalg.solve(Gs, rf[sel])
    return yyf - th @ rf[sel], th


def vleft(sel, th):
    return (yyv - 2 * th @ rv[sel] + th @ Gv[np.ix_(sel, sel)] @ th) / nv / VAR_Y


print(f"{len(names)} terms; angle {angle}; decays rM = {rM}, rS = {rS}")
sel = []
for k in range(1, 23):
    cand = [(rss(sel + [j])[0], j) for j in range(len(names)) if j not in sel]
    sel = sel + [min(cand)[1]]
    cur = rss(sel)[0]
    while True:                                                    # swaps
        best = (cur, None, None)
        for i in range(k):
            for j in range(len(names)):
                if j in sel:
                    continue
                trial = sel[:i] + [j] + sel[i + 1:]
                r = rss(trial)[0]
                if r < best[0] - 1e-9 * abs(cur):
                    best = (r, i, j)
        if best[1] is None:
            break
        sel[best[1]] = best[2]
        cur = best[0]
    r, th = rss(sel)
    print(f"k={k:2d} validation left {vleft(sel, th):.4%}  fit left {r / nf / VAR_Y:.4%}  " + "  ".join(f"{names[j]}={t:+.3f}" for j, t in zip(sel, th)))
    sys.stdout.flush()
