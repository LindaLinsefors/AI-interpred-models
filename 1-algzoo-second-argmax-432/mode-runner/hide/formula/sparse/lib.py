"""Library for the sparse selection of terms for y = zeta_runner / w_4 (definitions in ../fdata.py).

A term is (value factor)(Mp, S) x (age function)(aMp, aS).  Value factors: Mp+, S+, Mp, S, 1.  An age function is a
vector over the 90 cells (aMp, aS).  Least squares over any set of terms needs only the per-cell statistics of
stats.py.  Write G_a = B_a^T B_a for the 5 x 5 moment matrix of cell a; the column of a term (v, g) becomes the vector
with block a equal to g(a) B_a v, the target the vector with block a equal to B_a^{-T} r_a, and
    sum over states of (y - X c)^2 = |w - Z c|^2 + const.
So a fit over thousands of candidate terms is a regression in about 450 dimensions.

Ages: diag = (aS = aMp, x_t is a new maximum), after = (aS < aMp), before = (aS > aMp).
e = age of the older input of the pair at the event that made the pair: |aS - aMp| off the diagonal, aMp on it.
m = steps since that event: min(aS, aMp) off the diagonal, 0 on it (on the diagonal the event is now: the old
maximum M_{t-1} = S_t is overtaken by x_t).  So the diagonal is the m = 0 member of the family "before".
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
VAR_Y = 16.475
W42 = 42.75                                   # main clock, degrees per step (eigenvalue 0.951 e^{i 42.75 deg})
RHO_RUNNER = 0.9735                           # eigenvalue of the runner mode

CA, CS = np.repeat(np.arange(1, 10), 10), np.tile(np.arange(10), 9)     # aMp and aS of cell c = 10 (aMp - 1) + aS
VALUES = {"Mp+": [1, 0, 0, 0, 0], "S+": [0, 1, 0, 0, 0], "Mp": [1, 0, 1, 0, 0], "S": [0, 1, 0, 1, 0], "1": [0, 0, 0, 0, 1]}
VALUES7 = {**{k: v + [0, 0] for k, v in VALUES.items()}, "[S>0]": [0, 0, 0, 0, 0, 1, 0], "lam(S)": [0, 0, 0, 0, 0, 0, 1]}


def cell(aMp, aS):
    return 10 * (np.asarray(aMp) - 1) + np.asarray(aS)


def ages(aMp=CA, aS=CS):
    diag, after, before = aS == aMp, aS < aMp, aS > aMp
    return dict(aMp=aMp, aS=aS, diag=diag, after=after, before=before,
                e=np.where(diag, aMp, np.abs(aS - aMp)), m=np.where(diag, 0, np.minimum(aS, aMp)))


A = ages()
MASKS = {"all": A["e"] > 0, "diag": A["diag"], "off": ~A["diag"], "after": A["after"], "before": A["before"],
         "beforeD": A["before"] | A["diag"], "m0": A["m"] == 0, "after0": A["after"] & (A["m"] == 0),
         "m1": A["m"] == 1, "after1": A["after"] & (A["m"] == 1), "before1": A["before"] & (A["m"] == 1),
         "m01": A["m"] <= 1, "m2": A["m"] >= 2, "after2": A["after"] & (A["m"] >= 2), "before2": A["before"] & (A["m"] >= 2),
         "after12": A["after"] & (A["m"] >= 1), "before12": A["before"] & (A["m"] >= 1),
         "Mp1": A["aMp"] == 1, "Mp2": A["aMp"] >= 2}
MASKS17 = tuple(MASKS)[:17]       # the masks of select_all.py and select_focus.py (Mp1, Mp2 were added for select_beam.py)


def value_vector(name):
    return np.array(VALUES7[name], float)


# ---------------------------------------------------------------- statistics, whitening
def load(split, k=5, path=HERE / "stats.npz"):
    """Whitened statistics of a split ("train" or "val").  stats.npz is made by stats.py (about 3.5 min); it is not
    kept in this folder, so run stats.py first."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run  python -B stats.py > stats.txt  first")
    s = np.load(path)
    G, r, yy, n = s[f"{split}_G"][:, :k, :k], s[f"{split}_r"][:, :k], s[f"{split}_yy"], s[f"{split}_n"]
    B, w, cid = [], [], []
    for a in range(90):
        lam, U = np.linalg.eigh(G[a])
        keep = lam > 1e-10 * lam.max()
        B.append(np.sqrt(lam[keep])[:, None] * U[:, keep].T)
        w.append(U[:, keep].T @ r[a] / np.sqrt(lam[keep]))
        cid += [a] * keep.sum()
    w = np.concatenate(w)
    return dict(B=B, w=w, cid=np.array(cid), const=yy.sum() - w @ w, N=n.sum(), n=n, k=k)


def columns(W, terms):
    """Whitened columns (D x len(terms)) of terms (value name, 90-vector of the age function)."""
    k = W["k"]
    P = {v: np.concatenate([b @ value_vector(v)[:k] for b in W["B"]]) for v in {t[0] for t in terms}}
    return np.column_stack([P[v] * g[W["cid"]] for v, g in terms])


def fit(W, Z):
    c, *_ = np.linalg.lstsq(Z, W["w"], rcond=None)
    return c


def left(W, Z, c):
    """Variance left = mean squared error / Var(y)."""
    r = W["w"] - Z @ c
    return (r @ r + W["const"]) / W["N"] / VAR_Y


# ---------------------------------------------------------------- dictionary
def shapes(omegas, rhos, harmonics=(1, 2, 3), extra=True, aMp_decay=True):
    """name -> (90-vector over the cells, tuple of fitted nonlinear constants it uses).  aMp_decay=False leaves out
    rho^aMp outside the extra shapes (as in select_all.py and select_focus.py, which ran before it was added)."""
    e, m, aMp, aS = (A[k].astype(float) for k in ("e", "m", "aMp", "aS"))
    out = {"1": (np.ones(90), ())}
    for om in omegas:
        w = np.radians(om)
        for k in harmonics:
            for f, fn in ((np.cos, "cos"), (np.sin, "sin")):
                out[f"{fn}({k}*{om}*e)"] = (f(k * w * e), (("w", om),))
                if extra and k <= 2:
                    out[f"{fn}({k}*{om}*aMp)"] = (f(k * w * aMp), (("w", om),))
                    out[f"{fn}({k}*{om}*aS)"] = (f(k * w * aS), (("w", om),))
                    out[f"{fn}({k}*{om}*(aS-aMp))"] = (f(k * w * (aS - aMp)), (("w", om),))
    for rho in rhos:
        out[f"{rho}^m"] = (rho ** m, (("r", rho),))
        if extra:
            out[f"{rho}^e"] = (rho ** e, (("r", rho),))
            out[f"{rho}^aMp"] = (rho ** aMp, (("r", rho),))
            out[f"{rho}^aS"] = (rho ** aS, (("r", rho),))
        elif aMp_decay:
            out[f"{rho}^aMp"] = (rho ** aMp, (("r", rho),))
        for om in omegas:
            w = np.radians(om)
            out[f"{rho}^m*cos({om}*e)"] = (rho ** m * np.cos(w * e), (("r", rho), ("w", om)))
            out[f"{rho}^m*sin({om}*e)"] = (rho ** m * np.sin(w * e), (("r", rho), ("w", om)))
    if extra:
        for name, v in (("e", e), ("e^2", e ** 2), ("m", m), ("m^2", m ** 2), ("aMp", aMp), ("aS", aS), ("e*m", e * m)):
            out[name] = (v, ())
        for k in range(10):
            for name, v in (("e", e), ("m", m), ("aMp", aMp), ("aS", aS)):
                g = (v == k).astype(float)
                if g.any():
                    out[f"[{name}={k}]"] = (g, ())
    return out


def dictionary(omegas, rhos, masks=None, values=("Mp+", "S+", "Mp", "S", "1"), **kw):
    """List of candidate terms: dict(value, mask, shape, g (90-vector), consts)."""
    out, seen = [], set()
    for sname, (g, consts) in shapes(omegas, rhos, **kw).items():
        for mname in (masks or MASKS):
            gm = g * MASKS[mname]
            if not np.any(gm):
                continue
            for v in values:
                key = (v, tuple(np.round(gm / np.abs(gm).max() * np.sign(gm[np.flatnonzero(gm)[0]]), 9)))
                if key in seen:
                    continue
                seen.add(key)
                out.append(dict(value=v, mask=mname, shape=sname, g=gm, consts=consts))
    return out


def label(t):
    return f"{t['value']} * {t['mask']} * {t['shape']}"


# ---------------------------------------------------------------- forward selection
def forward(Wt, Wv, terms, steps, Zt=None, Zv=None, start=(), verbose=True, tol=1e-9):
    """Greedy forward selection (orthogonal least squares) on the training statistics; every step is refitted by least
    squares and scored on the validation statistics.  Returns the path: list of (selected indices, coef, train left, val left)."""
    Zt = columns(Wt, [(t["value"], t["g"]) for t in terms]) if Zt is None else Zt
    Zv = columns(Wv, [(t["value"], t["g"]) for t in terms]) if Zv is None else Zv
    n0 = (Zt ** 2).sum(0)
    Zp, r, sel, path = Zt.copy(), Wt["w"].copy(), list(start), []
    for j in sel:
        q = Zp[:, j] / np.linalg.norm(Zp[:, j])
        Zp -= np.outer(q, q @ Zp); r -= q * (q @ r)
    for step in range(steps):
        zz = (Zp ** 2).sum(0)
        gain = np.where(zz > tol * n0, (Zp.T @ r) ** 2 / np.maximum(zz, 1e-300), 0)
        gain[sel] = 0
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        sel.append(j)
        q = Zp[:, j] / np.sqrt(zz[j])
        Zp -= np.outer(q, q @ Zp); r -= q * (q @ r)
        c = fit(Wt, Zt[:, sel])
        lt, lv = left(Wt, Zt[:, sel], c), left(Wv, Zv[:, sel], c)
        path.append((list(sel), c, lt, lv))
        if verbose:
            print(f"  {len(sel):3d}  train {lt:.4%}  val {lv:.4%}   + {label(terms[j])}", flush=True)
    return path


def rss(W, Z):
    """Training residual sum of squares (whitened part only) of the least-squares fit on the columns Z."""
    c = fit(W, Z)
    r = W["w"] - Z @ c
    return r @ r


def swap_refine(Wt, Zt, sel, tol=1e-9, max_sweeps=10):
    """Improve a selected set of fixed size: replace one term at a time by the best other term while the training
    fit improves (a local search started from the greedy set)."""
    sel, n0 = list(sel), (Zt ** 2).sum(0)
    best = rss(Wt, Zt[:, sel])
    for _ in range(max_sweeps):
        changed = False
        for i in range(len(sel)):
            rest = sel[:i] + sel[i + 1:]
            Q, _ = np.linalg.qr(Zt[:, rest]) if rest else (np.zeros((Zt.shape[0], 0)), None)
            Zp = Zt - Q @ (Q.T @ Zt)
            r = Wt["w"] - Q @ (Q.T @ Wt["w"])
            zz = (Zp ** 2).sum(0)
            gain = np.where(zz > tol * n0, (Zp.T @ r) ** 2 / np.maximum(zz, 1e-300), 0)
            gain[rest] = 0
            j = int(np.argmax(gain))
            new = r @ r - gain[j]
            if j != sel[i] and new < best * (1 - 1e-9):
                sel[i], best, changed = j, new, True
        if not changed:
            break
    return sel


def beam(Wt, Zt, kmax, width=40, tol=1e-9):
    """Beam search for subsets of columns with small training error: at every size keep the `width` best sets, extend
    each by every column, keep the best `width` distinct sets of the next size.  Returns {size: best set}."""
    n0, w = (Zt ** 2).sum(0), Wt["w"]
    level, best = [()], {}
    for k in range(1, kmax + 1):
        cand = {}
        for S in level:
            if S:
                Q, _ = np.linalg.qr(Zt[:, list(S)])
                Zp, r = Zt - Q @ (Q.T @ Zt), w - Q @ (Q.T @ w)
            else:
                Zp, r = Zt, w
            zz = (Zp ** 2).sum(0)
            gain = np.where(zz > tol * n0, (Zp.T @ r) ** 2 / np.maximum(zz, 1e-300), 0)
            gain[list(S)] = -1
            base = r @ r
            for j in np.argsort(-gain)[:width]:
                if gain[j] <= 0:
                    break
                key = tuple(sorted(S + (int(j),)))
                val = base - gain[j]
                if key not in cand or val < cand[key]:
                    cand[key] = val
        level = sorted(cand, key=cand.get)[:width]
        best[k] = list(level[0])
    return best


def n_consts(terms, sel, free=lambda kind, val: not ((kind == "w" and val == W42) or (kind == "r" and val == RHO_RUNNER))):
    """Distinct fitted nonlinear constants (frequencies, decay rates) used by the selected terms.  The network's own
    constants (42.75 deg and 0.9735) are not counted by default."""
    return len({c for j in sel for c in terms[j]["consts"] if free(*c)})


# ---------------------------------------------------------------- evaluation on states
def predict(terms, sel, coef, q):
    """Prediction of the selected terms with coefficients coef for states q (arrays Mp, S, aMp, aS)."""
    Mp, S, c = np.asarray(q["Mp"], float), np.asarray(q["S"], float), cell(q["aMp"], q["aS"])
    base = np.column_stack([np.maximum(Mp, 0), np.maximum(S, 0), np.minimum(Mp, 0), np.minimum(S, 0), np.ones(len(S))])
    f = np.zeros(len(S))
    for j, a in zip(sel, coef):
        f += a * (base @ value_vector(terms[j]["value"])[:5]) * terms[j]["g"][c]
    return f
