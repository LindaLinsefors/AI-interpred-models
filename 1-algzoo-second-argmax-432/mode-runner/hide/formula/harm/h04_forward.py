"""Forward stepwise selection over a dictionary of terms  value x f(cell) x [cell in scope] x decay.

value: M = Mp+, or S = S+ (on the diagonal S+ = Mp+).  f: 1, cos/sin(w e), cos/sin(2 w e) with w = 42.75 deg,
sin of the signed age difference d = aS - aM (aM = age of M_t: d = -e after, +e before and on the diagonal),
alt = (-1)^e, e1 = [e = 1], aMp1 = [aMp = 1]; with "phi" the angle w e is replaced by the clock phase law phi(e).
Scopes: the six groups and unions of them (a term on a union shares one amplitude).
Decay: rM^(m-2) for M, rS^(m-2) for S in cells with m >= 2 (fixed: argv or 0.96, 0.98).
Each step adds the term that lowers the squared error on the fit set most (terms collinear with the selected ones
are skipped); validation left is printed.  Usage: python -B h04_forward.py [rM rS [phi]]
"""
import sys

import numpy as np

from hlib import FIT_SEEDS, GROUPS, PHI, VAL_SEEDS, VAR_Y, aMp, diag, dsg, e, free_cells, m, mse, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
rM, rS = (float(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (0.96, 0.98)
use_phi = len(sys.argv) > 3 and sys.argv[3] == "phi"
ang = np.nan_to_num(PHI[np.minimum(e, 9)]) if use_phi else np.radians(42.75) * e
angd = np.sign(dsg) * ang
F = {"1": np.ones(100), "c1": np.cos(ang), "s1": np.sin(ang), "c2": np.cos(2 * ang), "s2": np.sin(2 * ang),
     "s1d": np.sin(angd), "s2d": np.sin(2 * angd), "alt": (-1.0) ** e, "e1": (e == 1) * 1.0, "aMp1": (aMp == 1) * 1.0}
G = GROUPS
SC = {"diag": G["diag"], "a0": G["after m=0"], "a1": G["after m=1"], "a2": G["after m>=2"], "b1": G["before m=1"],
      "b2": G["before m>=2"]}
SC.update({"a01": SC["a0"] | SC["a1"], "a": SC["a0"] | SC["a1"] | SC["a2"], "b": SC["b1"] | SC["b2"], "m2": SC["a2"] | SC["b2"],
           "m1": SC["a1"] | SC["b1"], "young": SC["a0"] | SC["a1"] | SC["b1"], "nd": SC["a0"] | SC["a1"] | SC["a2"] | SC["b1"] | SC["b2"],
           "bd": SC["b1"] | SC["b2"] | SC["diag"], "all": np.any(list(SC.values()), axis=0)})
SC = {k: v & (fit["n"] > 0) for k, v in SC.items()}

names, FA, FB, seen = [], [], [], set()
for v in ("M", "S"):
    dec = np.where(m >= 2, (rM if v == "M" else rS) ** (m - 2.0), 1.0)
    for fn, f in F.items():
        for sn, s in SC.items():
            col = np.where(s, f * dec, 0.0)
            a = col if v == "M" else np.where(diag, col, 0.0)          # S+ = Mp+ on the diagonal
            bb = np.zeros(100) if v == "M" else np.where(diag, 0.0, col)
            key = (np.round(a, 9).tobytes(), np.round(bb, 9).tobytes())
            if (np.any(a) or np.any(bb)) and key not in seen:
                seen.add(key); names.append(f"{v}*{fn}*[{sn}]"); FA.append(a); FB.append(bb)
FA, FB = np.array(FA).T, np.array(FB).T
print(f"{len(names)} candidate terms; decays rM = {rM}, rS = {rS}; angle {'phi(e)' if use_phi else '42.75 e'}")


def gram(st):
    Gm = (np.einsum("ci,cj,c->ij", FA, FA, st["mm"]) + np.einsum("ci,cj,c->ij", FA, FB, st["ms"])
          + np.einsum("ci,cj,c->ij", FB, FA, st["ms"]) + np.einsum("ci,cj,c->ij", FB, FB, st["ss"]))
    return Gm, FA.T @ st["ym"] + FB.T @ st["ys"], st["yy"].sum(), st["n"].sum()


Gf, rf, yyf, nf = gram(fit)
Gv, rv, yyv, nv = gram(val)
A0, B0 = free_cells(fit)
free_left = mse(A0, B0, val) / VAR_Y
print(f"free cells, validation left {free_left:.4%}")
sel = []
for step in range(36):
    best = None
    for j in range(len(names)):
        if j in sel:
            continue
        S_ = sel + [j]
        Gs = Gf[np.ix_(S_, S_)]
        if sel:                                                       # skip terms (nearly) collinear with the selected ones
            schur = Gf[j, j] - Gf[j, sel] @ np.linalg.solve(Gf[np.ix_(sel, sel)], Gf[sel, j])
            if schur < 1e-7 * Gf[j, j]:
                continue
        th = np.linalg.solve(Gs, rf[S_])
        r = yyf - th @ rf[S_]
        if best is None or r < best[0]:
            best = (r, j, th)
    r, j, th = best
    sel.append(j)
    vl = (yyv - 2 * th @ rv[sel] + th @ Gv[np.ix_(sel, sel)] @ th) / nv / VAR_Y
    print(f"{step + 1:3d} +{names[j]:22s} fit left {r / nf / VAR_Y:.4%}   validation left {vl:.4%}")
