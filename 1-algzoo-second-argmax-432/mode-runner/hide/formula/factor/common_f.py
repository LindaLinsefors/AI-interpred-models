"""Shared helpers for the factor search: data sets (fit: seed 3, validation: seed 4), derived variables, scoring.

Variables of a state (all from Mp = M_{t-1}, S = S_t, aMp, aS):
  d = aS - aMp (signed age difference; < 0: runner-up arrived after the maximum, > 0: before it, 0: x_t is a new maximum)
  e = |d| off the diagonal, aMp on it (age of the maximum at the event that made the current pair)
  m = min(aS, aMp) off the diagonal (steps since that event), 0 on it
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fdata import VAR_Y, bench, data, lack, report     # noqa: E402,F401

P = lambda a: np.maximum(a, 0.0)
VAR = VAR_Y["normal"]


def derive(q):
    """Derived variables from the four quantities."""
    aMp, aS = q["aMp"].astype(int), q["aS"].astype(int)
    diag, after, before = aS == aMp, aS < aMp, aS > aMp
    d = aS - aMp
    e = np.where(diag, aMp, np.abs(d))
    m = np.where(diag, 0, np.minimum(aS, aMp))
    return dict(Mp=P(q["Mp"]), S=P(q["S"]), Mraw=q["Mp"], Sraw=q["S"], aMp=aMp, aS=aS, d=d, e=e, m=m,
                diag=diag, after=after, before=before)


CACHE = Path(r"C:\Users\linda\AppData\Local\Temp\claude\0c13cd028550ec56\23e260f3-210f-464f-9496-0871fee90061\scratchpad")
SAVE = ("y", "Mp", "S", "aMp", "aS", "t", "Sp", "T", "x", "M")


def load(n_fit=2_000_000, n_val=2_000_000):
    """Fit set (seed 3) and validation set (seed 4), each with its derived variables merged in (cached in the scratchpad)."""
    out = []
    for n, seed in ((n_fit, 3), (n_val, 4)):
        path = CACHE / f"data_seed{seed}_{n}.npz"
        if path.exists():
            q = dict(np.load(path))
        else:
            q = data(n, seed)
            q = {k: q[k] for k in SAVE}
            try:
                np.savez(path, **q)
            except OSError:
                pass
        out.append(dict(q, **derive(q)))
    return out


def mse(f, q):
    return np.mean((q["y"] - f) ** 2)


def left_nat(f, q):
    """Mean squared error on natural states as a share of Var(y) (= best possible share + lack share, up to noise)."""
    return mse(f, q) / VAR


def bench_left(f, b):
    """Variance left on the bench (best possible + lack), as a share of Var(y); and per configuration."""
    L = lack(f, b)
    tot = (b["v_ages"].mean() + L.mean()) / VAR
    return tot


def configs(q):
    return {"diag": q["aS"] == q["aMp"], "aS=0": q["aS"] == 0,
            "after": (q["aS"] > 0) & (q["aS"] < q["aMp"]), "before": q["aS"] > q["aMp"]}
