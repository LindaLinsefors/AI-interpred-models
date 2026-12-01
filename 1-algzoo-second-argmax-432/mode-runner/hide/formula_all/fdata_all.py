"""Shared data and scoring for mode-runner/formula_all.md.

The formula may use six quantities of a state (input sequence and step t; t uniform on 2..9, iid N(0,1) inputs):
    M = M_t, S = S_t, Mp = M_{t-1}, Sp = S_{t-1}, aMp = age of M_{t-1}, aSp = age of S_{t-1}
(ages counted back from the current step t: x_{t-a} has age a; both in 1..t).  These fix the case
(x_t below S_{t-1}, a new runner-up, a new maximum) and so also the ages of M_t and S_t.  y = zeta_runner / w_4.

bench(seed): 200,000 test states; for each, K = 32 fresh states drawn exactly from the population given the six.
Sampler: M_{t-1}, S_{t-1} at their ages, the other t - 2 earlier inputs iid below S_{t-1}, P(t) ~ F(S_{t-1})^(t-2)
on t >= max(aMp, aSp) (runner_pairs_ages.resample, pair "M_{t-1}, S_{t-1}"); then x_t = the state's own x_t if it
is a new runner-up or maximum, else a fresh input below S_{t-1}.  The factor F(S_{t-1}) of the last case does not
depend on t, so the law of t is unchanged.
lack(f) = (group mean - f)^2 - (group variance)/K: unbiased for E[(E[y | q] - f(q))^2].
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runner_given_four import DIST, y_final                 # noqa: E402
from runner_pairs_ages import groups, resample, states      # noqa: E402

VAR_Y = 16.475
KEEP = ("Mp", "Sp", "aMp", "aSp", "t", "M", "S", "x", "case", "aM", "aS")
FIXED = ("Mp", "Sp", "M", "S", "aMp", "aSp")
CONFIGS = {"x_t below S_(t-1), S after M": lambda b: (b["case"] == 0) & (b["aSp"] < b["aMp"]),
           "x_t below S_(t-1), S before M": lambda b: (b["case"] == 0) & (b["aSp"] > b["aMp"]),
           "x_t a new runner-up": lambda b: b["case"] == 1,
           "x_t a new maximum": lambda b: b["case"] == 2}


def sampler(rng, s, K, dist="normal"):
    X, t = resample(rng, s, K, "M_{t-1}, S_{t-1}", dist, False)
    _, cdf, ppf = DIST[dist]
    below = ppf(rng.random(t.shape) * cdf(s["Sp"])[:, None])
    X[..., 9] = np.where((s["case"] > 0)[:, None], s["x"][:, None], below)
    return X, t


def data(n, seed, dist="normal"):
    s = states(np.random.default_rng(seed), n, dist)
    return dict(y=y_final(s["X"]), **{k: s[k] for k in KEEP})


def bench(seed=2, n=200_000, K=32, dist="normal"):
    path = HERE / f"bench_all_seed{seed}.npz"
    if path.exists():
        return dict(np.load(path))
    rng = np.random.default_rng(seed)
    s = states(rng, n, dist)
    out = dict(y=y_final(s["X"]), K=K, **{k: s[k] for k in KEEP})
    out["m"], out["v"], _, moved, z = groups(rng, s, K, lambda r, sb: sampler(r, sb, K, dist), FIXED)
    assert moved == 0, moved
    print(f"seed {seed}: z of (group mean - own value) for quantities not fixed:", {k: round(x, 1) for k, x in z.items()})
    np.savez_compressed(path, **out)
    return out


def scores(f, b):
    """(variance left, scale-free variance left of y / M_(t-1) on S_t > 0.2, variance left per configuration)."""
    L = (b["m"] - f) ** 2 - b["v"] / b["K"]
    V = b["v"]
    pos = b["S"] > 0.2
    ratio = ((V[pos] + L[pos]) / b["Mp"][pos] ** 2).mean() / (b["y"][pos] / b["Mp"][pos]).var()
    return (V.mean() + L.mean()) / VAR_Y, ratio, {k: ((V[c(b)] + L[c(b)]).mean() * c(b).mean() / VAR_Y) for k, c in CONFIGS.items()}



if __name__ == "__main__":
    for seed in (2, 5):
        b = bench(seed)
        V, pos = b["v"], b["S"] > 0.2
        print(f"seed {seed}: best possible {V.mean() / VAR_Y:.2%}, scale-free "
              f"{(V[pos] / b['Mp'][pos] ** 2).mean() / (b['y'][pos] / b['Mp'][pos]).var():.2%}; by configuration "
              + "  ".join(f"{k}: {V[c(b)].mean() * c(b).mean() / VAR_Y:.2%}" for k, c in CONFIGS.items()))
