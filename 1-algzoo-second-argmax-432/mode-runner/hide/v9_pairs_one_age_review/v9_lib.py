"""Reviewer's own helpers for the review of runner_pairs_one_age.py (nothing here uses the lead's code).

Layout: column c of X (n, 10) holds the input of age 9 - c (column 9 is x_t); ages above t hold zeros.
A target is a dict: pair, which ("M": the age of the pair's maximum is fixed, "S": of its runner-up),
age (the fixed age), vmax, vrun (the two values), equal (True: S_t = M_{t-1} is one input).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2_contingency

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WS = HERE.parents[3]                                                 # workspace root
_z = np.load(WS / "reverse-engineered-networks" / "1-algzoo-second-argmax-432" / "code" / "m16_10_weights.npz")
w, W = _z["W_ih"][:, 0].astype(np.float64), _z["W_hh"].astype(np.float64)
O = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]
_ev, _V = np.linalg.eig(W[np.ix_(O, O)])
_k = int(np.argmin(np.abs(_ev - 0.9735)))
assert abs(_ev[_k].imag) < 1e-12 and abs(_ev[_k].real - 0.9735) < 1e-3
_l = np.linalg.inv(_V)[_k].real
LY = _l / (_l @ W[O, 4]) / w[4]                                      # y = h_t[O] @ LY
AGE = 9 - np.arange(10)
KEYS = {"M_t, S_t": ("M", "aM", "S", "aS"), "M_t, S_{t-1}": ("M", "aM", "Sp", "aSp"),
        "M_{t-1}, S_t": ("Mp", "aMp", "S", "aS"), "M_{t-1}, S_{t-1}": ("Mp", "aMp", "Sp", "aSp")}
COMBOS = [(pair, which) for pair in KEYS for which in "MS"]


def y_of(X, chunk=500_000):
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        h = np.zeros((len(x), 16))
        for c in range(10):
            h = np.maximum(x[:, c, None] * w + h @ W.T, 0.0)
        out[i:i + chunk] = h[:, O] @ LY
    return out


def quantities(X, t):
    """M_t, S_t (largest two of x_0..x_t), M_{t-1}, S_{t-1} (of x_0..x_{t-1}), their ages, x_t and the case
    (0: x_t below S_{t-1}, 1: new runner-up, 2: new maximum)."""
    r = np.arange(len(t))

    def top2(A):
        c1 = A.argmax(1); v1 = A[r, c1]; A = A.copy(); A[r, c1] = -np.inf; c2 = A.argmax(1)
        return v1, 9 - c1, A[r, c2], 9 - c2

    win = np.where(AGE <= t[:, None], X, -np.inf)
    q = dict(t=t, x=X[:, 9])
    q["M"], q["aM"], q["S"], q["aS"] = top2(win)
    win[:, 9] = -np.inf
    q["Mp"], q["aMp"], q["Sp"], q["aSp"] = top2(win)
    q["case"] = (q["x"] > q["Sp"]).astype(int) + (q["x"] > q["Mp"])
    return q


def natural(rng, n, dist):
    t = rng.integers(2, 10, n)
    X = rng.standard_normal((n, 10)) if dist == "normal" else rng.uniform(-1, 1, (n, 10))
    X[AGE > t[:, None]] = 0.0
    return X, t


def fixed_age(q, tg):
    kM, kaM, kS, kaS = KEYS[tg["pair"]]
    return q[kaM if tg["which"] == "M" else kaS]


def free_age(q, tg):
    kM, kaM, kS, kaS = KEYS[tg["pair"]]
    return q[kaS if tg["which"] == "M" else kaM]


def target_mask(q, tg, eps):
    """Natural states with exactly the target's age, its values within eps, and the same equality between the values."""
    kM, kaM, kS, kaS = KEYS[tg["pair"]]
    m = (fixed_age(q, tg) == tg["age"]) & (np.abs(q[kM] - tg["vmax"]) < eps)
    if tg.get("equal"):
        return m & (q["S"] == q["Mp"])
    m &= np.abs(q[kS] - tg["vrun"]) < eps
    return m & (q["S"] != q["Mp"]) if tg["pair"] == "M_{t-1}, S_t" else m


def scan(args):
    """One chunk of natural states: the states that hit each target (worker of the pool)."""
    seed, n, dist, targets, eps = args
    X, t = natural(np.random.default_rng(seed), n, dist)
    q = quantities(X, t)
    out = []
    for tg in targets:
        m = target_mask(q, tg, eps)
        out.append((X[m], t[m]))
    return out


def summary(X, t, tg):
    """What is compared for a set of states: y, counts of t, of the age that is not fixed, and of the cases."""
    q = quantities(X, t); y = y_of(X)
    return dict(n=len(t), y=y, q=q, mean=y.mean() if len(t) else np.nan, sd=y.std(ddof=1) if len(t) > 1 else np.nan,
                t=np.bincount(t, minlength=10), age=np.bincount(free_age(q, tg), minlength=10), case=np.bincount(q["case"], minlength=3))


def chi_p(c1, c2):
    """p-value of the two-sample chi-square test on two count vectors (cells empty in both are dropped)."""
    keep = (c1 + c2) > 0
    if keep.sum() < 2 or c1.sum() == 0 or c2.sum() == 0:
        return np.nan
    return chi2_contingency(np.array([c1[keep], c2[keep]]))[1]


def z_mean(a, b):
    return (a["mean"] - b["mean"]) / np.sqrt(a["sd"] ** 2 / a["n"] + b["sd"] ** 2 / b["n"])


def name(tg):
    kM, kaM, kS, kaS = KEYS[tg["pair"]]
    lab = tg["pair"].split(", ")
    val = f"{lab[0]} = {lab[1]} = {tg['vmax']}" if tg.get("equal") else f"{lab[0]} = {tg['vmax']}, {lab[1]} = {tg['vrun']}"
    return f"{val}, age of {lab[tg['which'] == 'S']} = {tg['age']}"


def targets(dist):
    """Two to four targets for each of the eight combinations, covering every branch of the lead's resample."""
    T = [("M_t, S_t", "M", 0, 1.2, 0.6), ("M_t, S_t", "M", 3, 1.2, 0.6), ("M_t, S_t", "M", 1, 0.8, -0.1),
         ("M_t, S_t", "S", 0, 1.2, 0.6), ("M_t, S_t", "S", 4, 1.2, 0.6), ("M_t, S_t", "S", 1, 1.5, 0.2),
         ("M_{t-1}, S_{t-1}", "M", 1, 1.2, 0.6), ("M_{t-1}, S_{t-1}", "M", 5, 1.0, 0.3),
         ("M_{t-1}, S_{t-1}", "S", 1, 1.2, 0.6), ("M_{t-1}, S_{t-1}", "S", 6, 1.0, 0.3),
         ("M_{t-1}, S_t", "M", 2, 1.0, 1.0), ("M_{t-1}, S_t", "M", 1, 1.2, 0.6), ("M_{t-1}, S_t", "M", 4, 1.2, 0.6),
         ("M_{t-1}, S_t", "S", 3, 1.0, 1.0), ("M_{t-1}, S_t", "S", 0, 1.2, 0.6), ("M_{t-1}, S_t", "S", 2, 1.2, 0.6), ("M_{t-1}, S_t", "S", 5, 1.0, 0.3),
         ("M_t, S_{t-1}", "M", 0, 1.5, 0.5), ("M_t, S_{t-1}", "M", 1, 1.5, 0.5), ("M_t, S_{t-1}", "M", 4, 1.2, 0.6),
         ("M_t, S_{t-1}", "S", 1, 1.5, 0.5), ("M_t, S_{t-1}", "S", 3, 1.2, 0.6), ("M_t, S_{t-1}", "S", 2, 1.0, 0.8)]
    conv = (lambda v: v) if dist == "normal" else (lambda v: round(float(2 * ndtr(v) - 1), 2))   # same quantile for uniform inputs
    return [dict(pair=p, which=wh, age=a, vmax=conv(vm), vrun=conv(vr), equal=vm == vr) for p, wh, a, vm, vr in T]


def one_row(tg, variant, dist, t=None):
    """A one-row state dictionary for the lead's resample: the target's fixed quantities, the quantities they
    determine, and arbitrary numbers (two variants) in everything else, which resample must not use."""
    junk = [dict(Mp=0.913, Sp=-0.442, M=1.731, S=0.272, aM=1, aS=2, aMp=1, aSp=2, t=9),
            dict(Mp=1.411, Sp=0.207, M=1.955, S=0.4, aM=2, aS=0, aMp=3, aSp=1, t=2)][variant]
    if dist == "uniform":
        junk = {k: v / 2.1 if isinstance(v, float) else v for k, v in junk.items()}
    s, cases, a = dict(junk), [0, 1, 2], tg["age"]
    kM, kaM, kS, kaS = KEYS[tg["pair"]]
    s[kM], s[kS], s[kaM if tg["which"] == "M" else kaS] = tg["vmax"], tg["vrun"], a
    if tg["pair"] == "M_t, S_t" and tg["which"] == "M":
        if a == 0:                                                   # x_t = M_t is a new maximum, so M_{t-1} = S_t
            cases, s["Mp"] = [2], s["S"]
        else:                                                        # M_{t-1} = M_t
            cases, s["Mp"], s["aMp"] = [0, 1], s["M"], a
    elif tg["pair"] == "M_t, S_t":
        cases = [1] if a == 0 else [0, 2]                            # age 0: x_t = S_t is a new runner-up
        if a == 0:
            s["Mp"] = s["M"]
    elif tg["pair"] == "M_{t-1}, S_t":
        if tg.get("equal"):                                          # one input: x_t is a new maximum
            cases, s["aS"], s["aMp"], s["aM"] = [2], a, a, 0
        else:
            s["M"] = s["Mp"]                                         # x_t below M_{t-1}
            if tg["which"] == "M":
                cases, s["aM"] = [0, 1], a
            elif a == 0:
                cases = [1]
            else:
                cases, s["Sp"], s["aSp"] = [0], s["S"], a
    elif tg["pair"] == "M_t, S_{t-1}" and tg["which"] == "M":
        if a == 0:
            cases = [2]
        else:
            cases, s["Mp"], s["aMp"] = [0, 1], s["M"], a
    s["case"] = cases[0] if variant == 0 else cases[-1]
    if t is not None:
        s["t"] = t
    return {k: np.array([v]) for k, v in s.items()}
