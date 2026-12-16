"""Juniper, 2026-12-16, Linda's question on table 8 of ../report.md: is the large spread over events of the tape's piece
(and of the whole margin) real variation in how the event is stored, or only the scale of the event?

Events: new maxima of handover.py (block A, same seed and draws).  y = the piece, event run minus baseline run, in raw
score units (not divided by anything), at steps t, t+1, t+2.
  A. One scale: y / scale for several scales; spread relative to the mean (sd / |mean|).
  B. A linear law in the three values (old maximum M, old runner-up S, new maximum x): share of the variance of y that
     is left (1 - R^2), pooled, per age e of the old maximum, and per (e, age of the old runner-up).
The network is homogeneous of degree 1, so if the piece were a fixed function of the ages times the values, B would
leave nothing; what B leaves is variation that the three values and two ages do not account for.

Output: handover_normalise.txt.   Run: python -B handover_normalise.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                             # noqa: E402
from modes import IS_COMPLEX, LEFT, RIGHT                   # noqa: E402

ORD = np.array(ORD)
TAPE4 = ["short", "h2", "h3", "alt"]


def run(X, upto):
    h = np.zeros((len(X), 16)); H = []
    for c in range(upto + 1):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H.append(h)
    return np.stack(H, 1)


rng = np.random.default_rng(1212)
D = {k: [] for k in ("M", "S", "x", "e", "eS", "tape0", "tape1", "tape2", "all0", "all1", "all2")}
for te in range(3, 8):
    X = rng.standard_normal((400_000, 10))
    pre = X[:, :te]
    o = np.argsort(pre, 1)
    pM, pS = o[:, -1], o[:, -2]
    r = np.arange(len(X))
    Mp, Sp, x = pre[r, pM], pre[r, pS], X[:, te]
    quiet = (Sp > 0) & (pM <= te - 2) & (pS <= te - 2)
    Xe = X.copy(); Xe[:, te + 1:] = 0
    Xb = Xe.copy(); Xb[:, te] = 0
    He, Hb = run(Xe, te + 2), run(Xb, te + 2)
    m = quiet & (x > Mp)
    for k, v in (("M", Mp[m]), ("S", Sp[m]), ("x", x[m]), ("e", te - pM[m]), ("eS", te - pS[m])):
        D[k].append(v)
    for j in range(3):
        tau = te + j
        dU = U[9 - (tau - pM[m])] - U[9 - (tau - pS[m])]
        d = He[m, tau] - Hb[m, tau]
        tape = sum((2 if IS_COMPLEX[k] else 1) * np.real((d[:, ORD] @ LEFT[k]) * (dU[:, ORD] @ RIGHT[k])) for k in TAPE4)
        D[f"tape{j}"].append(tape); D[f"all{j}"].append(np.einsum("ij,ij->i", d, dU))
D = {k: np.concatenate(v) for k, v in D.items()}
M, S, x, e, eS = D["M"], D["S"], D["x"], D["e"], D["eS"]
out = [f"New maxima: {len(M):,} events (handover.py, block A).  y = piece of the margin 'old maximum - old runner-up', event minus baseline, raw score units.", ""]
SC = {"old maximum M (the report's choice)": M, "old gap M - S": M - S, "new maximum x": x, "rise x - M": x - M, "x - S": x - S}
out.append("A. One scale: sd / |mean| of y / scale over events        tape, step t   t+1    t+2   |  all parts, step t   t+1    t+2")
for name, sc in SC.items():
    row = []
    for part in ("tape", "all"):
        for j in range(3):
            v = D[f"{part}{j}"] / sc
            row.append(v.std() / abs(v.mean()))
    out.append(f"   y / {name:36s}" + "".join(f"{v:9.2f}" for v in row[:3]) + "   |      " + "".join(f"{v:9.2f}" for v in row[3:]))
out.append("")


def left(y, groups):
    """Share of Var(y) left by y ~ a M + b S + c x fitted separately in each group."""
    res = np.zeros_like(y)
    for g in np.unique(groups):
        m = groups == g
        F = np.stack([M[m], S[m], x[m]], 1)
        if m.sum() < 30:
            res[m] = y[m] - y[m].mean(); continue
        res[m] = y[m] - F @ np.linalg.lstsq(F, y[m], rcond=None)[0]
    return res.var() / y.var(), res.std()


out.append("B. Linear law y = a M + b S + c x: share of the variance of y left | sd of what is left (raw score units; sd of y itself in the first row)")
out.append("                                                  tape, step t        t+1           t+2      |  all parts, step t        t+1           t+2")
out.append("   sd of y                                     " + "".join(f"{D[f'tape{j}'].std():14.1f}" for j in range(3)) + "   |   " + "".join(f"{D[f'all{j}'].std():14.1f}" for j in range(3)))
for name, g in (("one law for all events", np.zeros(len(M), int)), ("one law per age e of the old maximum", e), ("one law per (e, age of the old runner-up)", e * 100 + eS)):
    row = [left(D[f"{part}{j}"], g) for part in ("tape", "all") for j in range(3)]
    out.append(f"   {name:44s}" + "".join(f"  {a:5.3f} |{b:5.1f}" for a, b in row[:3]) + "   |   " + "".join(f"  {a:5.3f} |{b:5.1f}" for a, b in row[3:]))

# C. The simplest law per pair of ages (appendix A of ../report.md): y = k(e, e_S) (M - S), one number per pair;
#    and with a second term for the new maximum, y = k1 (M - S) + k2 (x - M).  Share of the variance of y left.
out.append("")
out.append("C. One number per pair of ages: y = k(e, e_S) (M - S).  Share of the variance of y left, over events with both ages 2..7:")
pair = e * 100 + eS
for part, lab in (("all", "whole margin"), ("tape", "tape's piece")):
    row = []
    for j in range(3):
        y = D[f"{part}{j}"]; r1 = np.zeros_like(y); r2 = np.zeros_like(y)
        for g in np.unique(pair):
            m = pair == g
            gap = M[m] - S[m]
            r1[m] = y[m] - gap * (gap @ y[m]) / (gap @ gap)
            F = np.stack([gap, x[m] - M[m]], 1)
            r2[m] = y[m] - F @ np.linalg.lstsq(F, y[m], rcond=None)[0]
        row.append((r1.var() / y.var(), r2.var() / y.var()))
    out.append(f"   {lab:14s} k (M - S): " + ", ".join(f"{a:.3f}" for a, _ in row) + "   |   k1 (M - S) + k2 (x - M): " + ", ".join(f"{b:.3f}" for _, b in row) + "   (steps t, t+1, t+2)")
out.append("")
out.append("k(e, e_S) for the whole margin at step t, score units per unit of the old gap M - S; rows e = 2..7, columns e_S = 2..7; then events per pair")
y = D["all0"]
for a in range(2, 8):
    cells, cnts = [], []
    for b in range(2, 8):
        m = (e == a) & (eS == b)
        gap = M[m] - S[m]
        cells.append(f"{(gap @ y[m]) / (gap @ gap):7.1f}" if m.sum() else "      .")
        cnts.append(f"{int(m.sum()):6d}")
    out.append(f"   e = {a}: " + " ".join(cells) + "    | " + " ".join(cnts))
(HERE / "handover_normalise.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
