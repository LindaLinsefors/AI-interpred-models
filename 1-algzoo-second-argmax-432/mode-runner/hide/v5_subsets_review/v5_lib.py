"""Reviewer's own helpers for checking runner_subsets.resample (nothing here uses the lead's describe/natural).

Layout as in the lead's files: a state is (X, t), X (n, 10), column c holds the input of age 9 - c
(column 9 is x_t), ages above t hold zeros.  Names: Mp = M_{t-1}, Sp = S_{t-1}, M = M_t, S = S_t, x = x_t.
case: 0 = below (x < Sp), 1 = new runner-up (Sp < x < Mp), 2 = new maximum (x > Mp).
"""
import sys
import types
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LEAD = HERE.parent
sys.path.insert(0, str(LEAD))
import runner_subsets as rs                                          # noqa: E402  (the code under review)
from runner_given_four import y_final                                # noqa: E402  (RNN + runner coordinate)

AGE = 9 - np.arange(10)
KEYS = ("Mp", "Sp", "M", "S")
# which quantities are the same number, per case
CLASSES = {0: [{"M", "Mp"}, {"S", "Sp"}, {"x"}], 1: [{"M", "Mp"}, {"S", "x"}, {"Sp"}], 2: [{"M", "x"}, {"S", "Mp"}, {"Sp"}]}


def values(X, t, ages=False):
    """Mp, Sp, M, S, x, case, t of the states (X, t), by sorting the prefix."""
    pre = np.where(AGE <= t[:, None], X, -np.inf); pre[:, 9] = -np.inf
    x = X[:, 9].copy()
    if ages:
        order = np.argsort(pre, 1)
        a = dict(aMp=9 - order[:, 9], aSp=9 - order[:, 8])
    else:
        a = {}
    pre.sort(1)
    Mp, Sp = pre[:, 9].copy(), pre[:, 8].copy()
    return dict(Mp=Mp, Sp=Sp, M=np.maximum(Mp, x), S=np.maximum(np.minimum(Mp, x), Sp), x=x,
                case=(x > Sp).astype(np.int64) + (x > Mp), t=t, **a)


def natural(rng, n, ages=False, dist="normal"):
    """n states of the population: t uniform on 2..9, x_0..x_t iid N(0,1) or Unif(-1,1)."""
    t = rng.integers(2, 10, n)
    X = np.where(AGE <= t[:, None], rng.standard_normal((n, 10)) if dist == "normal" else rng.uniform(-1, 1, (n, 10)), 0.0)
    return X, values(X, t, ages)


def stratum(f, c):
    """The cases that the fixed set f cannot tell from case c (reviewer's derivation: S = Sp marks 'below',
    S = Mp or M > Mp marks 'new maximum', and 'new runner-up' is known only when both others are)."""
    f = set(f)
    ident = {0: {"Sp", "S"} <= f, 2: {"Mp", "S"} <= f or {"Mp", "M"} <= f}
    ident[1] = ident[0] and ident[2]
    return (c,) if ident[c] else tuple(k for k in range(3) if not ident[k])


def known(f, c):
    """The quantities among Mp, Sp, M, S, x that f determines throughout the stratum of case c."""
    out = set()
    for v in KEYS + ("x",):
        cands = set(f)
        for k in stratum(f, c):
            cands &= next(cl for cl in CLASSES[k] if v in cl)
        if cands:
            out.add(v)
    return out


def poisoned(s, f, label=min):
    """A copy of the state dictionary s that keeps only what f determines: every other value is NaN, the case is
    replaced by one label per stratum (label = min or max), t is set to 2, and all other keys are dropped."""
    case = s["case"]
    out = dict(t=np.full(len(case), 2), case=np.select([case == c for c in range(3)], [label(stratum(f, c)) for c in range(3)]))
    for v in KEYS + ("x",):
        keep = np.select([case == c for c in range(3)], [v in known(f, c) for c in range(3)]).astype(bool)
        out[v] = np.where(keep, s[v], np.nan)
    return out


def mutant(*replacements):
    """The lead's module with pieces of its source text replaced (to show that a test can fail)."""
    src = (LEAD / "runner_subsets.py").read_text(encoding="utf-8")
    for old, new in replacements:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    mod = types.ModuleType("runner_subsets_mutant"); mod.__file__ = str(LEAD / "runner_subsets.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod
