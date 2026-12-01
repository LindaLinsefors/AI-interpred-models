"""Shared data and scoring for the formula of mode-runner/formula_M_(t-2)_S_t.md.

The formula may use four quantities of a state (input sequence and step t; t uniform on 2..9, iid N(0,1) inputs):
    M = M_{t-2} (largest of x_0..x_{t-2}),  S = S_t (second largest of x_0..x_t),  aM, aS = their ages,
ages counted back from the current step t (x_{t-a} has age a; aM in 2..t, aS in 0..t).  y = zeta_runner / w_4.

There is no exact conditional sampler for this pair, so a formula f is scored on natural test states:
variance left = E[(y - f)^2] / Var(y).  The best possible value, E[Var(y | M, S, aM, aS)] / Var(y), is estimated by
nearest neighbours as in ../runner_pairs_lags.py (same discrete quantities, nearest in the plane of the two values,
k = 1, 2, 4, 8, extrapolated to distance 0); the discrete quantities include whether S_t is the same input as M_{t-2}.
Scale-free measure: y / M_{t-2} on the states with M_{t-2} > 0.2 and S_t > 0.2.

Configurations (all fixed by the four quantities):
    "below":  S_t < M_{t-2}, aS != aM.  Then x_{t-1}, x_t < M_{t-2}, so M_t = M_{t-1} = M_{t-2}.
    "one over":  S_t = M_{t-2} (aS = aM): exactly one of x_{t-1}, x_t is above M_{t-2}.
    "two over":  S_t > M_{t-2} (aS <= 1): both x_{t-1}, x_t are above M_{t-2}.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runner_given_four import AGE, natural, y_final        # noqa: E402

KS = (1, 2, 4, 8)
CONFIGS = {"below (S_t < M_{t-2})": lambda b: b["conf"] == 0,
           "one over (S_t = M_{t-2})": lambda b: b["conf"] == 1,
           "two over (S_t > M_{t-2})": lambda b: b["conf"] == 2}


def data(n, seed, chunk=1_000_000):
    out = []
    for i, ss in enumerate(np.random.SeedSequence(seed).spawn(max(n // chunk, 1))):
        s = natural(np.random.default_rng(ss), min(n, chunk), "normal")
        X, t = s["X"], s["t"]
        win = np.where((AGE >= 2) & (AGE <= t[:, None]), X, -np.inf)            # x_0..x_{t-2}
        c = win.argmax(1)
        d = dict(y=y_final(X), t=t, M=X[np.arange(len(t)), c], aM=9 - c, S=s["S"], aS=s["top_age"][:, 1],
                 Mt=s["M"], aMt=s["top_age"][:, 0], Mp=s["Mp"], aMp=s["aMp"], Sp=s["Sp"], aSp=s["aSp"],
                 x1=X[:, 8], x0=X[:, 9])
        d["conf"] = np.where(d["aS"] == d["aM"], 1, np.where(d["S"] > d["M"], 2, 0))
        out.append(d)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def nn_half(b, extra_key=None):
    """Per state: half the squared difference of y with its k-th nearest neighbour (same discrete quantities),
    and the squared distance; for k in KS."""
    from scipy.spatial import cKDTree
    key = (b["conf"] * 11 + b["aM"]) * 11 + b["aS"] + (0 if extra_key is None else 1000 * extra_key)
    order = np.argsort(key, kind="stable")
    half, d2 = np.full((len(key), len(KS)), np.nan), np.zeros((len(key), len(KS)))
    for idx in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        if len(idx) <= max(KS):
            continue
        pts = np.column_stack([b["M"][idx], b["S"][idx]])
        dd, jj = cKDTree(pts).query(pts, k=[k + 1 for k in KS], workers=-1)
        half[idx] = (b["y"][idx][:, None] - b["y"][idx][jj]) ** 2 / 2
        d2[idx] = dd ** 2
    return half, d2


def extrapolate(half, d2, w):
    """sum_i w_i half_i / n for every k, extrapolated linearly in the mean squared distance to 0
    (states in groups too small to match, a few in 10^5, count as 0)."""
    ok = np.isfinite(half[:, 0]) & (w != 0)
    v = (half[ok] * w[ok, None]).sum(0) / len(w)
    return np.polyfit(d2[ok].mean(0), v, 1)[1]


def scale_mask(b):
    return (b["M"] > 0.2) & (b["S"] > 0.2)


def scores(f, b):
    """(variance left, scale-free variance left, variance left per configuration as a share of the total)."""
    r2, var = (b["y"] - f) ** 2, b["y"].var()
    m = scale_mask(b)
    ratio = (r2[m] / b["M"][m] ** 2).mean() / (b["y"][m] / b["M"][m]).var()
    return r2.mean() / var, ratio, {k: r2[c(b)].sum() / len(r2) / var for k, c in CONFIGS.items()}


def best(b, half, d2):
    """The same three for the best possible function of the four quantities (nearest-neighbour estimate)."""
    var, n, m = b["y"].var(), len(b["y"]), scale_mask(b)
    one = np.ones(n)
    ratio = extrapolate(half, d2, m / np.where(m, b["M"], 1) ** 2) / m.mean() / (b["y"][m] / b["M"][m]).var()
    return extrapolate(half, d2, one) / var, ratio, {k: extrapolate(half, d2, c(b).astype(float)) / var for k, c in CONFIGS.items()}


if __name__ == "__main__":
    for seed in (2, 5):
        b = data(5_000_000, seed)
        half, d2 = nn_half(b)
        v, r, c = best(b, half, d2)
        print(f"seed {seed}: {len(b['y']):,} states, Var(y) {b['y'].var():.4f}; best possible {v:.2%}, scale-free {r:.2%}")
        print("   by configuration (share of the total variance):", "  ".join(f"{k}: {x:.2%}" for k, x in c.items()))
        print("   shares of states:", "  ".join(f"{k}: {c(b).mean():.3f}" for k, c in CONFIGS.items()))
        print("   k = 1 .. 8 raw:", np.nanmean(half, 0) / b["y"].var())
