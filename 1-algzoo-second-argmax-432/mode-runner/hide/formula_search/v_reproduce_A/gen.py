"""Independent state generator for the formula re-check (cases (0,1), (0,>1), (1,0)).

Population: t uniform on 2..9, x_0..x_t iid N(0,1). Rejection sampling: raw states are drawn from
the population and kept when (a(M_t), a(S_t)) falls in the wanted case. Inputs are padded with
zeros in front to length 10 (column c holds x_{t-(9-c)}, so the age of column c is 9 - c).
y = Re(LEFT["runner"]) . h_t[ORD] / w[4].
Usage: python -B gen.py <seed> <n_per_case>   -> writes states_<seed>.npz beside this script.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "mechanistic-report" / "hide"))
from modes import w, W, ORD, LEFT  # noqa: E402

CASES = {"01": (0, 1), "0g": (0, 2), "10": (1, 0)}      # 2 stands for ">1"
L_RUN = np.real(LEFT["runner"])


def top2(Xm):
    """Largest and second largest of masked rows (-inf = absent): values and columns."""
    c1 = Xm.argmax(1)
    v1 = Xm[np.arange(len(Xm)), c1]
    X2 = Xm.copy()
    X2[np.arange(len(Xm)), c1] = -np.inf
    c2 = X2.argmax(1)
    v2 = X2[np.arange(len(Xm)), c2]
    return v1, c1, v2, c2


def case_code(a):
    return np.minimum(a, 2)


def raw_chunk(rng, n):
    t = rng.integers(2, 10, n)
    X = rng.standard_normal((n, 10))
    col = np.arange(10)[None, :]
    X[col < (9 - t)[:, None]] = 0.0
    return t, X


def quantities(t, X):
    n = len(t)
    col = np.arange(10)[None, :]
    first = (9 - t)[:, None]
    q = {"t": t}
    for name, last in (("", 9), ("p", 8), ("pp", 7)):
        Xm = np.where((col >= first) & (col <= last), X, -np.inf)
        v1, c1, v2, c2 = top2(Xm)
        a1, a2 = 9 - c1, 9 - c2
        absent = ~np.isfinite(v2)                  # only S_{t-2} at t = 2
        v2 = np.where(absent, 0.0, v2)
        a2 = np.where(absent, 2, a2)
        key = {"": "t", "p": "p", "pp": "pp"}[name]
        q["M" + key], q["S" + key] = v1, v2
        q["aM" + key], q["aS" + key] = a1, a2
    q["xt"], q["xp"] = X[:, 9], X[:, 8]
    # run the RNN (front zeros keep h = 0 exactly: no biases)
    h = np.zeros((n, 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0.0)
    q["y"] = h[:, ORD] @ L_RUN / w[4]
    return q


def generate(seed, n_per_case, chunk=2_000_000):
    rng = np.random.default_rng(seed)
    kept = {k: [] for k in CASES}
    count = {k: 0 for k in CASES}
    n_raw = 0
    while min(count.values()) < n_per_case:
        t, X = raw_chunk(rng, chunk)
        n_raw += chunk
        col = np.arange(10)[None, :]
        Xm = np.where(col >= (9 - t)[:, None], X, -np.inf)
        _, c1, _, c2 = top2(Xm)
        cm, cs = case_code(9 - c1), case_code(9 - c2)
        for k, (am, as_) in CASES.items():
            if count[k] >= n_per_case:
                continue
            sel = (cm == am) & (cs == as_)
            kept[k].append((t[sel], X[sel]))
            count[k] += sel.sum()
    out = {}
    for k in CASES:
        t = np.concatenate([a for a, _ in kept[k]])[:n_per_case]
        X = np.concatenate([b for _, b in kept[k]])[:n_per_case]
        q = quantities(t, X)
        for name, v in q.items():
            out[f"{k}_{name}"] = v
    out["n_raw"] = n_raw
    return out


if __name__ == "__main__":
    seed, n = int(sys.argv[1]), int(sys.argv[2])
    d = generate(seed, n)
    np.savez(HERE / f"states_{seed}.npz", **d)
    print("seed", seed, "raw states", d["n_raw"], {k: len(d[f"{k}_y"]) for k in CASES})
