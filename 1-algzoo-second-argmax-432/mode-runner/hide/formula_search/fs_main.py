"""Main-case variants for the deep dive of 2026-12-11 (Linda: main case only, M_t > 0 and S_t > 0; find the best formula).

Main case = both M_t and S_t at least two steps old.  Variants differ in the states they cover and the quantities a
formula may use:
  main        all main-case states; values M_t, S_t; ages a(M_t), a(S_t)               (= the 12-10 search)
  nru, ovt    after a new runner-up (a(S_t) < a(M_t)), after an overtaking (a(M_t) < a(S_t)); same quantities
  *_sv        the same plus S_prev, the runner-up just before the last event (value part S_prev+ and S_prev-)
  *_ind       side variants: also indicator terms 1[e = 1] and 1[a_new = 2] times a value (outside Linda's rule)
  *_sva       side variants: also the age of S_prev (simple functions only, no products)
Ages are counted back from t; e = |a(M_t) - a(S_t)|, a_new = min(a(M_t), a(S_t)).  S_prev = second largest of the
inputs older than a_new (0 if there is none); a(S_prev) is its age where S_prev > 0, else 0.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_common as C                                            # noqa: E402

C.NAMES.update({"Sv": "S_prev", "aSv": "a(S_prev)"})


def quantities(X, t):
    q = C.quantities(X, t)
    a_new = np.minimum(q["aM"], q["aS"])
    win = np.where((C.AGE > a_new[:, None]) & (C.AGE <= t[:, None]), X, -np.inf)
    idx = np.argsort(-win, 1)[:, :2]
    val = np.take_along_axis(win, idx, 1)
    ok = np.isfinite(val[:, 1])
    q["Sv"] = np.where(ok, val[:, 1], 0.0)
    q["aSv"] = np.where(ok & (q["Sv"] > 0), 9 - idx[:, 1], 0)            # age of S_prev only where S_prev > 0
    return q


def _base(v):
    return v.split("_")[0]


def mask(q, v):
    m = (q["case"] == 6) & (q["S"] > 0)
    b = _base(v)
    if b == "nru":
        m &= q["aS"] < q["aM"]
    elif b == "ovt":
        m &= q["aM"] < q["aS"]
    return m


VARIANTS = ["main", "nru", "ovt", "main_sv", "nru_sv", "ovt_sv", "main_ind", "main_sv_ind", "main_sva"]


def raw_groups_1age(v):
    """Only functions of single ages (Linda 12-11: is there a good formula without the gap?): each age's functions
    alone (phased cosines allowed), and products f(a(M_t)) g(a(S_t)) of single columns (fixed-phase cos or sin, powers,
    u, u^2, u r^u), each product one term with one number.  No argument combines the two ages."""
    values = ["M", "S"] + (["Sv"] if "_sv" in v else [])
    fg = [("1", [("const",)])]
    single = {}
    for a in ("aM", "aS"):
        u = ("a", a)
        groups = C.f_groups(u)
        fg += [(f"{lab} of {a}", cols) for lab, cols in groups]
        single[a] = [c for _, cols in groups for c in cols]
    for c1 in single["aM"]:
        for c2 in single["aS"]:
            fg.append((f"{c1} * {c2}", [("mul", c1, c2)]))
    return [(val, s, lab, cols) for val in values for s in (1, -1) for lab, cols in fg]


LIN1_U = [("a", "aM"), ("a", "aS"), ("d", "aM", "aS"), ("s", "aM", "aS")]
COEF = {("a", "aM"): (1, 0), ("a", "aS"): (0, 1), ("d", "aM", "aS"): (1, -1), ("s", "aM", "aS"): (1, 1)}


def coef(u):
    if u[0] == "n":
        c = coef(tuple(u[1]))
        return (-c[0], -c[1])
    return COEF[tuple(u)]


def _runner_exponent(col):
    """Coefficients (on a(M_t), a(S_t)) of the exponent of the runner base 0.9735 in one column, or None."""
    k = col[0]
    if k in ("pow", "upow") and abs(col[1] - C.RUNNER) < 1e-9:
        return coef(tuple(col[2]))
    return None


def raw_groups_lin1(v):
    """Linda 12-11 15:43: split cases; every exponent is a combination of a(M_t), a(S_t) with coefficients -1, 0 or +1
    (no 2 a(M_t) or 2 a(S_t)).  Arguments u: a(M), a(S), a(M) - a(S), a(M) + a(S) and their negatives.  Terms: one function
    of one argument, or 0.9735^v times one function, as long as the combined exponent of 0.9735 keeps each age's
    coefficient in {-1, 0, 1}."""
    values = ["M", "S"] + (["Sv"] if "_sv" in v else [])
    us = LIN1_U + [("n", list(u)) for u in LIN1_U]
    pos = "_lin1p" in v          # Linda 15:44: no negative coefficient in any exponent (powers, damped cosines, 0.9735^v)
    is_exp = lambda col: col[0] in ("pow", "upow", "dosc") or col[0] == "prod"
    nonneg = lambda u: min(coef(u)) >= 0
    def allowed(u, cols):
        return not pos or nonneg(u)          # strict (Linda 15:45): no argument with a minus sign at all, so no gap
    fg = [("1", [("const",)])]
    for u in us:
        fg += [(f"{lab} of {u}", cols) for lab, cols in C.f_groups(u) if allowed(u, cols)]
    for v1 in us:
        c1 = coef(v1)
        if pos and not nonneg(v1):
            continue
        for u2 in us:
            if u2 == v1:
                continue
            for lab, cols in C.f_groups(u2):
                if not allowed(u2, cols):
                    continue
                ok = True
                for col in cols:
                    re = _runner_exponent(col)
                    if re is not None and (abs(c1[0] + re[0]) > 1 or abs(c1[1] + re[1]) > 1):
                        ok = False
                if ok:
                    fg.append((f"runner^{v1} * {lab} of {u2}", [("prod", v1, c) for c in cols]))
    return [(val, s, lab, cols) for val in values for s in (1, -1) for lab, cols in fg]


_u_eval = C.u_eval


def u_eval(q, u):
    u = tuple(u)
    if u[0] == "n":
        return -u_eval(q, tuple(u[1]))
    if u[0] == "s":
        return q[u[1]].astype(float) + q[u[2]].astype(float)
    return _u_eval(q, u)


C.u_eval = u_eval


def raw_groups(v):
    if "_1age" in v:
        return raw_groups_1age(v)
    if "_lin1" in v:
        return raw_groups_lin1(v)
    sv, ind, sva = "_sv" in v, "_ind" in v, "_sva" in v
    values = ["M", "S"] + (["Sv"] if (sv or sva) else [])
    ages = ["aM", "aS"]
    us = C.u_list(ages)
    fg = [("1", [("const",)])]
    for u in us:
        fg += [(f"{lab} of {u}", cols) for lab, cols in C.f_groups(u)]
    for u1 in [u for u in us if u[0] in ("a", "mn", "mx")]:          # runner^{u1} * f(u2), as in the 12-10 main case
        for u2 in us:
            if u2 != u1:
                fg += [(f"runner^{u1} * {lab} of {u2}", [("prod", u1, c) for c in cols]) for lab, cols in C.f_groups(u2)]
    if ind:
        fg += [("1[e=1]", [("ind", ["ad", "aM", "aS"], 1)]), ("1[a_new=2]", [("ind", ["mn", "aM", "aS"], 2)])]
    if sva:
        for u in [("a", "aSv"), ("d", "aSv", "aM"), ("d", "aSv", "aS")]:
            fg += [(f"{lab} of {u}", cols) for lab, cols in C.f_groups(u)]
    return [(val, s, lab, cols) for val in values for s in (1, -1) for lab, cols in fg]


def build_spec(q, v, seed=0):
    old = C.raw_groups
    C.raw_groups = lambda case: raw_groups(v)
    try:
        return C.build_spec(q, None, seed)
    finally:
        C.raw_groups = old


# indicator columns for fs_common.f_eval
_f_eval = C.f_eval


def f_eval(q, f, cache):
    if f[0] == "ind":
        return (C.u_eval(q, tuple(f[1])) == f[2]).astype(float)
    if f[0] == "mul":
        return f_eval(q, f[1], cache) * f_eval(q, f[2], cache)
    return _f_eval(q, f, cache)


C.f_eval = f_eval
