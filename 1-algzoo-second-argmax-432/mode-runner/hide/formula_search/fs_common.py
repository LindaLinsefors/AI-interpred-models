"""Shared definitions for the Pareto search of formulas for the runner coordinate (mode-runner/formula_pareto.md).

States: (sequence, t), t uniform on 2..9, inputs iid N(0,1); X stored by age (column c holds the input of age 9 - c,
zeros above t).  y = zeta_runner / w_4.  Ages are counted back from t (x_{t-a} has age a).

Cases by (a_M, a_S) = ages of M_t, S_t, each 0, 1 or ">1" (coded 2); (0,0) and (1,1) cannot occur:
    0 (0,1)  1 (0,>1)  2 (1,0)  3 (1,>1)  4 (>1,0)  5 (>1,1)  6 (>1,>1) = main case.
Main case: values M_t, S_t and ages a_M, a_S only.  Other cases: values M_t, M_{t-1}, M_{t-2}, S_t, S_{t-1}, S_{t-2},
x_t, x_{t-1} and the ages of the first six.  S_{t-2} does not exist at t = 2: value 0, age 2 (= the age of M_{t-2}).

A term is c * f(u) * v with v = max(value, 0) or min(value, 0) and f from a fixed list (FCOLS); terms whose f has a
free phase (cos and sin of the same argument) are one "group" with two columns.  Candidate set = all groups (value
part, f-group), deduplicated by the span of their columns on pilot rows of the case.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AGE = 9 - np.arange(10)
CASES = ["(0,1)", "(0,>1)", "(1,0)", "(1,>1)", "(>1,0)", "(>1,1)", "(>1,>1)"]
CODE = {(0, 1): 0, (0, 2): 1, (1, 0): 2, (1, 2): 3, (2, 0): 4, (2, 1): 5, (2, 2): 6}

# eigenvalues of the resting map (mechanistic-report/hide/modes.py): modulus, angle in degrees
RUNNER, LEVEL, ALT = 0.97349, 1.00989, -0.9283
OSC = {"clock": 42.748, "h2": 83.281, "h3": 124.781}                                    # undamped, free phase
DOSC = {"clock": (0.95088, 42.748), "h2": (0.93701, 83.281), "h3": (0.83734, 124.781), "short": (0.73499, 42.995)}
REAL = {"runner": RUNNER, "level": LEVEL, "alt": ALT, "sign": -1.0}                    # sign: (-1)^u, undamped alt

VALUES_MAIN = ["M", "S"]
VALUES_SPECIAL = ["M", "Mp", "Mpp", "S", "Sp", "Spp", "x0", "x1"]                        # x0 = x_t, x1 = x_{t-1}
AGES_MAIN = ["aM", "aS"]
AGES_SPECIAL = ["aM", "aS", "aMp", "aSp", "aMpp", "aSpp"]
NAMES = {"M": "M_t", "Mp": "M_{t-1}", "Mpp": "M_{t-2}", "S": "S_t", "Sp": "S_{t-1}", "Spp": "S_{t-2}", "x0": "x_t",
         "x1": "x_{t-1}", "aM": "a(M_t)", "aS": "a(S_t)", "aMp": "a(M_{t-1})", "aSp": "a(S_{t-1})",
         "aMpp": "a(M_{t-2})", "aSpp": "a(S_{t-2})"}


def quantities(X, t):
    """All quantities of the states X (n, 10), t (n,)."""
    q = {"t": t, "x0": X[:, 9], "x1": X[:, 8]}
    for lag, suf in ((0, ""), (1, "p"), (2, "pp")):
        win = np.where((AGE >= lag) & (AGE <= t[:, None]), X, -np.inf)
        idx = np.argsort(-win, 1)[:, :2]
        val = np.take_along_axis(win, idx, 1)
        ok = np.isfinite(val[:, 1])
        q["M" + suf], q["aM" + suf] = val[:, 0], 9 - idx[:, 0]
        q["S" + suf] = np.where(ok, val[:, 1], 0.0)
        q["aS" + suf] = np.where(ok, 9 - idx[:, 1], q["aM" + suf])
    q["case"] = _case(q)
    return q


def _case(q):
    cm, cs = np.minimum(q["aM"], 2), np.minimum(q["aS"], 2)
    lut = np.full((3, 3), -1)
    for (a, b), c in CODE.items():
        lut[a, b] = c
    return lut[cm, cs]


def natural(rng, n):
    t = rng.integers(2, 10, n)
    X = np.where(AGE <= t[:, None], rng.standard_normal((n, 10)), 0.0)
    return X, t


def y_final(X, W, w, ORD, L):
    h = np.zeros((len(X), 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
    return h[:, ORD] @ L


# ---------------------------------------------------------------- the candidate functions of the ages
def u_list(ages):
    """Arguments u: each age, and for each pair the signed and absolute difference, min and max."""
    us = [("a", a) for a in ages]
    for a, b in combinations(ages, 2):
        us += [("d", a, b), ("ad", a, b), ("mn", a, b), ("mx", a, b)]
    return us


def u_eval(q, u):
    if u[0] == "a":
        return q[u[1]].astype(float)
    a, b = q[u[1]].astype(float), q[u[2]].astype(float)
    return {"d": a - b, "ad": np.abs(a - b), "mn": np.minimum(a, b), "mx": np.maximum(a, b)}[u[0]]


def f_groups(u):
    """The f-groups of one argument u: list of (name, [f-column descriptions])."""
    g = []
    for k, deg in OSC.items():
        g.append((f"cos({k})", [("osc", deg, "c", u), ("osc", deg, "s", u)]))
    for k, (r, deg) in DOSC.items():
        g.append((f"damped {k}", [("dosc", r, deg, "c", u), ("dosc", r, deg, "s", u)]))
    for k, r in REAL.items():
        g.append((f"{k}^u", [("pow", r, u)]))
    g.append(("u", [("lin", u)]))
    for k, r in {"runner": RUNNER, "level": LEVEL, **{f"|{k}|": m for k, (m, _) in DOSC.items()}}.items():
        g.append((f"u*{k}^u", [("upow", r, u)]))          # 12-10: u*r^u, found by the checks of 12-02
    g.append(("u^2", [("sq", u)]))
    return g


def f_eval(q, f, cache):
    key = json.dumps(f)
    if key in cache:
        return cache[key]
    kind = f[0]
    if kind == "const":
        out = np.ones(len(q["t"]))
    elif kind == "prod":                                         # runner^{u1} * base(u2)
        out = RUNNER ** u_eval(q, tuple(f[1])) * f_eval(q, f[2], cache)
    else:
        u = u_eval(q, tuple(f[-1]))
        if kind == "osc":
            out = (np.cos if f[2] == "c" else np.sin)(np.radians(f[1]) * u)
        elif kind == "dosc":
            out = f[1] ** u * (np.cos if f[3] == "c" else np.sin)(np.radians(f[2]) * u)
        elif kind == "pow":
            out = np.sign(f[1]) ** u * abs(f[1]) ** u
        elif kind == "upow":
            out = u * f[1] ** u
        elif kind == "lin":
            out = u
        elif kind == "sq":
            out = u ** 2
    cache[key] = out
    return out


def raw_groups(case):
    """All candidate groups of a case before deduplication: (value, sign, label, [f-columns])."""
    main = case == 6
    values, ages = (VALUES_MAIN, AGES_MAIN) if main else (VALUES_SPECIAL, AGES_SPECIAL)
    fg = [("1", [("const",)])]
    us = u_list(ages)
    for u in us:
        fg += [(f"{lab} of {u}", cols) for lab, cols in f_groups(u)]
    if main:                                                     # products runner^{u1} * f(u2), u1 a 'level' age
        for u1 in [u for u in us if u[0] in ("a", "mn", "mx")]:
            for u2 in us:
                if u2 != u1:
                    fg += [(f"runner^{u1} * {lab} of {u2}", [("prod", u1, c) for c in cols]) for lab, cols in f_groups(u2)]
    return [(v, s, lab, cols) for v in values for s in (1, -1) for lab, cols in fg]


def value_part(q, v, s):
    return np.maximum(q[v], 0) if s > 0 else np.minimum(q[v], 0)


def build_spec(q, case, seed=0):
    """Deduplicate the candidate groups of a case on its pilot rows q; return the spec (json-able)."""
    rng = np.random.default_rng(seed)
    n = len(q["t"])
    r = rng.standard_normal((n, 2))
    cache, seen, groups = {}, {}, []
    for v, s, lab, cols in raw_groups(case):
        X = np.column_stack([value_part(q, v, s) * f_eval(q, c, cache) for c in cols])
        if np.abs(X).max() < 1e-12:
            continue
        Q, R = np.linalg.qr(X)
        rank = int((np.abs(np.diag(R)) > 1e-9 * max(np.abs(np.diag(R)).max(), 1e-300)).sum())
        if rank < X.shape[1]:                                    # e.g. sin of an argument that is always 0
            keep = [j for j in range(X.shape[1]) if np.abs(R[j, j]) > 1e-9 * np.abs(np.diag(R)).max()]
            cols = [cols[j] for j in keep]
            X = X[:, keep]
            Q, _ = np.linalg.qr(X)
        sig = Q @ (Q.T @ r)                                      # projection of two random vectors: the span
        key = tuple(np.round(sig[:50].ravel() / (np.abs(sig).max() + 1e-300), 7)) + (len(cols),)
        if key in seen:
            continue
        seen[key] = len(groups)
        groups.append(dict(value=v, sign=s, label=lab, cols=cols))
    return groups


def design(q, spec):
    """Columns of all groups of a spec, in order; returns X (n, D) and the group of each column."""
    cache, out, gid = {}, [], []
    for i, g in enumerate(spec):
        vp = value_part(q, g["value"], g["sign"])
        for c in g["cols"]:
            out.append(vp * f_eval(q, c, cache))
            gid.append(i)
    return np.column_stack(out), np.array(gid)
