"""Juniper, 2026-12-30 (units brainstorm). Helpers: the state described by levels on the input axis.

For a state h (inputs up to x_(t-1) read), each level is a value of the NEXT input x_t:
  L4            x_t above it: neuron 4 fires at step t
  L7 L1 L6 L8   x_t above it: that comparator is off at step t
  L5            x_t above it: neuron 5 fires at step t+1 (x_(t+1) = 0)
  L9            x_t above it: neuron 9 fires at step t+1 (x_(t+1) = 0)
  c(age a)      'claimed value' of the input that arrived a steps before x_t: x_t above it (and below L4):
                x_t's score at step t is above that input's score
  xstar         x_t above it (and below L4): the network names x_t at step t
All are first crossings of piecewise linear functions of x_t, found by bisection.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w   # noqa: E402,F401


def step(h, x):
    return np.maximum(h @ W.T + x[:, None] * w, 0)


def first_crossing(cond, lo, hi, it=45):
    """cond(x) False at lo, True at hi where a crossing exists; returns the crossing (nan if none)."""
    ok = cond(hi) & ~cond(lo)
    lo, hi = lo.copy(), hi.copy()
    for _ in range(it):
        mid = (lo + hi) / 2
        c = cond(mid)
        hi = np.where(c, mid, hi)
        lo = np.where(c, lo, mid)
    return np.where(ok, hi, np.nan)


def levels(h, n_old=9, claimed=True):
    """dict with L4, L7, L1, L6, L8, L5, L9, xstar and C (claimed values, column j = age j+1)."""
    n = len(h)
    lo, hi, zero = np.full(n, -6.0), np.full(n, 8.0), np.zeros(n)
    out = {"L4": first_crossing(lambda x: step(h, x)[:, 4] > 0, lo, hi)}
    for k in (7, 1, 6, 8):
        out[f"L{k}"] = first_crossing(lambda x, k=k: step(h, x)[:, k] <= 0, lo, hi)
    out["L5"] = first_crossing(lambda x: step(step(h, x), zero)[:, 5] > 0, lo, hi)
    out["L9"] = first_crossing(lambda x: step(step(h, x), zero)[:, 9] > 0, lo, hi)
    top = out["L4"] - 1e-9
    sc = lambda x: step(h, x) @ U.T
    out["xstar"] = first_crossing(lambda x: sc(x).argmax(1) == 9, lo, top)
    if claimed:
        C = np.full((n, n_old), np.nan)
        for j in range(n_old):
            row = 9 - (j + 1)
            C[:, j] = first_crossing(lambda x, row=row: sc(x)[:, 9] >= sc(x)[:, row], lo, top)
        out["C"] = C
    return out
