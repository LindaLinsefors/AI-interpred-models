"""Shared data and scoring for the formula of mode-runner/formula_M_t_S_t.md.

The formula may use four quantities of a state (input sequence and step t; t uniform on 2..9, iid inputs):
    M = M_t,  S = S_t,  aM = age of M_t,  aS = age of S_t,
ages counted back from the current step t (x_{t-a} has age a; both ages are in 0..t).  y = zeta_runner / w_4.

bench(seed): 200,000 test states.  For each, K = 32 fresh states drawn exactly from the population given
(M, S, aM, aS) ("ages", runner_pairs_ages.resample) and given (M, S) alone ("vals", runner_subsets.resample).
lack(f) = (group mean - f)^2 - (group variance)/K per state: unbiased for E[(E[y | q] - f(q))^2].
Scale-free measure: the ratio y / M_t on the states with S_t > 0.2.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runner_given_four import y_final                       # noqa: E402
from runner_pairs_ages import groups, resample, states      # noqa: E402
from runner_subsets import resample as resample_values      # noqa: E402

PAIR = "M_t, S_t"
VAR_Y = 16.475
KEEP = ("Mp", "Sp", "aMp", "aSp", "t", "M", "S", "x", "case", "aM", "aS")
CONFIGS = {"x_t a new maximum (aM = 0)": lambda b: b["aM"] == 0,
           "x_t a new runner-up (aS = 0)": lambda b: b["aS"] == 0,
           "runner-up after (0 < aS < aM)": lambda b: (b["aS"] > 0) & (b["aS"] < b["aM"]),
           "runner-up before (aS > aM > 0)": lambda b: (b["aM"] > 0) & (b["aS"] > b["aM"])}


def data(n, seed, dist="normal"):
    s = states(np.random.default_rng(seed), n, dist)
    return dict(y=y_final(s["X"]), **{k: s[k] for k in KEEP})


def bench(seed=2, n=200_000, K=32, dist="normal"):
    path = HERE / f"bench_mt_seed{seed}.npz"
    if path.exists():
        return dict(np.load(path))
    rng = np.random.default_rng(seed)
    s = states(rng, n, dist)
    out = dict(y=y_final(s["X"]), K=K, **{k: s[k] for k in KEEP})
    out["m_ages"], out["v_ages"], _, moved, _ = groups(rng, s, K, lambda r, sb: resample(r, sb, K, PAIR, dist, False), ("M", "S", "aM", "aS"))
    assert moved == 0, moved
    out["m_vals"], out["v_vals"], _, moved, _ = groups(rng, s, K, lambda r, sb: resample_values(r, sb, K, ("M", "S"), dist), ("M", "S"))
    assert moved == 0, moved
    np.savez_compressed(path, **out)
    return out


def lack(f, b, which="ages"):
    return (b[f"m_{which}"] - f) ** 2 - b[f"v_{which}"] / b["K"]


def scores(f, b, which="ages"):
    """(variance left, scale-free variance left on S > 0.2, variance left per configuration)."""
    L = lack(f, b, which)
    V = b[f"v_{which}"]
    pos = b["S"] > 0.2
    ratio = ((V[pos] + L[pos]) / b["M"][pos] ** 2).mean() / (b["y"][pos] / b["M"][pos]).var()
    return (V.mean() + L.mean()) / VAR_Y, ratio, {k: ((V[c(b)] + L[c(b)]).mean() * c(b).mean() / VAR_Y) for k, c in CONFIGS.items()}


def best(b, which="ages"):
    pos = b["S"] > 0.2
    V = b[f"v_{which}"]
    return V.mean() / VAR_Y, (V[pos] / b["M"][pos] ** 2).mean() / (b["y"][pos] / b["M"][pos]).var(), \
        {k: V[c(b)].mean() * c(b).mean() / VAR_Y for k, c in CONFIGS.items()}


if __name__ == "__main__":
    for seed in (2, 5):
        b = bench(seed)
        v, r, c = best(b)
        print(f"seed {seed}: best possible {v:.2%}, scale-free {r:.2%}; best of the two values {best(b, 'vals')[0]:.2%}")
        print("   by configuration:", "  ".join(f"{k}: {x:.2%}" for k, x in c.items()))
