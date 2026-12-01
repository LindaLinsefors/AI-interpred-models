"""Reviewer's own helpers (independent of the lead's describe / y_final / modes.py).

Layout: column c of X (n, 10) holds the input of age 9 - c (column 9 is x_t); ages above t hold zeros.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                                   # workspace root
_d = np.load(ROOT / "reverse-engineered-networks" / "1-algzoo-second-argmax-432" / "code" / "m16_10_weights.npz")
w = _d["W_ih"][:, 0].astype(np.float64)
W = _d["W_hh"].astype(np.float64)
O = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]
_ev, _V = np.linalg.eig(W[np.ix_(O, O)])
_k = int(np.argmin(np.abs(_ev - 0.9735)))
EIG = _ev[_k]
_l = np.linalg.inv(_V)[_k]
_l = _l / (_l @ W[O, 4])
assert np.abs(_l.imag).max() < 1e-9
LY = _l.real / w[4]                                      # y = h[O] @ LY
AGE = 9 - np.arange(10)
TT = np.arange(2, 10)
CDF = {"normal": ndtr, "uniform": lambda c: (np.clip(c, -1, 1) + 1) / 2}
PAIRS = {"M_t, S_t": ("M", "aM", "S", "aS"), "M_t, S_{t-1}": ("M", "aM", "Sp", "aSp"),
         "M_{t-1}, S_t": ("Mp", "aMp", "S", "aS"), "M_{t-1}, S_{t-1}": ("Mp", "aMp", "Sp", "aSp")}


def y_age(X, chunk=500_000):
    """y of the final state for rows in the age layout (zeros in front)."""
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        h = np.zeros((len(x), 16))
        for c in range(10):
            h = np.maximum(x[:, c, None] * w + h @ W.T, 0.0)
        out[i:i + chunk] = h[:, O] @ LY
    return out


def y_time(x, t):
    """y of h_t for sequences x (n, 10) in time order, read at step t (n,): no zero padding used."""
    h = np.zeros((len(x), 16))
    for c in range(10):
        hn = np.maximum(x[:, c, None] * w + h @ W.T, 0.0)
        h = np.where((c <= t)[:, None], hn, h)
    return h[:, O] @ LY


def desc(X, t):
    """Quantities of the states (X in the age layout, t)."""
    r = np.arange(len(X))
    valid = AGE <= t[:, None]
    win = np.where(valid, X, -np.inf)
    pre = win.copy(); pre[:, 9] = -np.inf
    out = dict(t=t, x=X[:, 9].copy())
    for a, kv, ka, k3 in ((win, "M", "aM", "third"), (pre, "Mp", "aMp", None)):
        c1 = a.argmax(1); v1 = a[r, c1]; a[r, c1] = -np.inf
        c2 = a.argmax(1); v2 = a[r, c2]; a[r, c2] = -np.inf
        out[kv], out[ka] = v1, 9 - c1
        out["S" + kv[1:]], out["aS" + kv[1:]] = v2, 9 - c2
        if k3:
            out[k3] = a.max(1)
    out["case"] = (out["x"] > out["Sp"]).astype(int) + (out["x"] > out["Mp"])
    return out


def natural(rng, n, dist):
    t = rng.integers(2, 10, n)
    X = rng.standard_normal((n, 10)) if dist == "normal" else rng.uniform(-1, 1, (n, 10))
    X[AGE > t[:, None]] = 0.0
    return X, t


def target_mask(d, tg, delta):
    kM, kaM, kS, kaS = PAIRS[tg["pair"]]
    return ((d[kaM] == tg["aM"]) & (d[kaS] == tg["aS"])
            & (np.abs(d[kM] - tg["vM"]) < delta) & (np.abs(d[kS] - tg["vS"]) < delta))


def one_row(tg, garbage_age=9, garbage_case=0, t=2):
    """State dictionary for the lead's resample(): the target's fixed quantities, what they imply, garbage elsewhere."""
    s = dict(Mp=np.nan, Sp=np.nan, M=np.nan, S=np.nan, aM=garbage_age, aS=garbage_age, aMp=garbage_age, aSp=garbage_age,
             case=garbage_case, t=t)
    kM, kaM, kS, kaS = PAIRS[tg["pair"]]
    s[kM], s[kaM], s[kS], s[kaS] = tg["vM"], tg["aM"], tg["vS"], tg["aS"]
    if tg["pair"] == "M_{t-1}, S_t":
        if tg["vM"] == tg["vS"]:                         # S_t = M_{t-1}: x_t is a new maximum
            s["case"] = 2
        else:                                            # M_t = M_{t-1}
            s["M"], s["aM"], s["case"] = tg["vM"], tg["aM"], int(tg["aS"] == 0)
    if tg["pair"] == "M_t, S_{t-1}":
        if tg["aM"] == 0:
            s["case"] = 2
        else:
            s["Mp"], s["aMp"] = tg["vM"], tg["aM"]
    return {k: np.array([v]) for k, v in s.items()}


def p_t(tg, dist):
    """Reviewer's derivation of P(t | pair, ages) on t = 2..9."""
    F, pair, t = CDF[dist], tg["pair"], TT.astype(float)
    if pair == "M_t, S_t":
        p = F(tg["vS"]) ** (t - 1) * (t >= max(tg["aM"], tg["aS"]))
    elif pair == "M_{t-1}, S_{t-1}":
        p = F(tg["vS"]) ** (t - 2) * (t >= max(tg["aM"], tg["aS"]))
    elif pair == "M_{t-1}, S_t":
        if tg["vM"] == tg["vS"]:
            p = F(tg["vM"]) ** (t - 1) * (t >= tg["aM"])
        else:
            p = F(tg["vS"]) ** (t - 1) * (t >= max(tg["aM"], tg["aS"]))
    else:
        if tg["aM"] == 0:
            p = (t - 1) * F(tg["vS"]) ** (t - 2) * (t >= tg["aS"])
        else:
            p = F(tg["vS"]) ** (t - 2) * (t >= max(tg["aM"], tg["aS"]))
    return p / p.sum()


def selfcheck():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4000, 10)); t = rng.integers(2, 10, 4000)
    X = np.zeros_like(x)
    for i in range(len(x)):
        X[i, 9 - t[i]:] = x[i, :t[i] + 1]
    assert np.abs(y_age(X) - y_time(x, t)).max() < 1e-9
    d = desc(X, t)
    for i in range(len(x)):
        win, pre = x[i, :t[i] + 1], x[i, :t[i]]
        o, p = np.argsort(-win), np.argsort(-pre)
        assert (d["M"][i], d["S"][i], d["third"][i]) == (win[o[0]], win[o[1]], win[o[2]])
        assert (d["aM"][i], d["aS"][i]) == (t[i] - o[0], t[i] - o[1])
        assert (d["Mp"][i], d["Sp"][i], d["aMp"][i], d["aSp"][i]) == (pre[p[0]], pre[p[1]], t[i] - p[0], t[i] - p[1])
    sys.path.insert(0, str(HERE.parent))
    import runner_given_four as lead
    assert np.abs(lead.y_final(X) - y_age(X)).max() < 1e-9
    return f"self-check passed (runner eigenvalue {EIG.real:.5f}; y matches the lead's y_final and a run without zero padding)"


if __name__ == "__main__":
    print(selfcheck())
