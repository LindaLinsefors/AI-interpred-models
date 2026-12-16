"""Juniper, 2026-12-16, for tables 6 and 8 of ../report.md (Linda asked for the spread beside each mean): mean and
standard deviation over events of each part's piece of the margin, event run minus baseline run, per unit of the old
maximum.  Same seed, draws and selections as handover.py; the means must reproduce the tables (printed for comparison).

Output: handover_spread.txt.   Run: python -B handover_spread.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                             # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT            # noqa: E402

ORD = np.array(ORD)
TAPE4 = ["short", "h2", "h3", "alt"]
ROWS = ["all parts", "echo", "neuron 4", "neuron 5", "neuron 9", "tape (four modes)", "short", "h2", "h3", "alt",
        "trans", "runner", "clock", "level"]


def run(X, upto):
    h = np.zeros((len(X), 16)); H = []
    for c in range(upto + 1):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H.append(h)
    return np.stack(H, 1)


def pieces(h, dU):
    """Per state: each part's piece of the margin with readout dU (n, 16)."""
    out = {}
    for k in NAMES:
        z = h[:, ORD] @ LEFT[k]
        out[k] = (2 if IS_COMPLEX[k] else 1) * np.real(z * (dU[:, ORD] @ RIGHT[k]))
    for p in (4, 5, 9):
        out[f"neuron {p}"] = h[:, p] * dU[:, p]
    out["tape (four modes)"] = sum(out[k] for k in TAPE4)
    out["all parts"] = np.einsum("ij,ij->i", h, dU)
    return out


rng = np.random.default_rng(1212)
vals = {(ev, j, k): [] for ev in "AB" for j in range(3) for k in ROWS}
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
    for ev, m in (("A", quiet & (x > Mp)), ("B", quiet & (x > Sp) & (x < Mp) & (He[:, te, 4] == 0))):
        for j in range(3):
            tau = te + j
            iM, iS = 9 - (tau - pM[m]), 9 - (tau - pS[m])
            dU = (U[iM] - U[iS]) if ev == "A" else (U[9 - j][None, :] - U[iS])       # A: old max - old runner-up; B: new - old runner-up
            pe, pb = pieces(He[m, tau], dU), pieces(Hb[m, tau], dU)
            for k in ROWS:
                vals[(ev, j, k)].append((pe[k] - pb[k]) / Mp[m])
out = []
for ev, name in (("B", "table 6: a new runner-up, margin 'new input - old runner-up'"), ("A", "table 8: a new maximum, margin 'old maximum - old runner-up'")):
    n = sum(len(v) for v in vals[(ev, 0, "all parts")])
    out.append(f"{name}; {n:,} events; mean (standard deviation over events), per unit of the old maximum")
    out.append("   part                     step t            step t+1          step t+2")
    for k in ROWS:
        cells = []
        for j in range(3):
            v = np.concatenate(vals[(ev, j, k)])
            cells.append(f"{v.mean():7.1f} ({v.std():5.1f})")
        out.append(f"   {k:20s} " + "   ".join(cells))
    out.append("")
(HERE / "handover_spread.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
