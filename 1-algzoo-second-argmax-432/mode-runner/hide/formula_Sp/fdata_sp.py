"""Shared data and scoring for the formula of mode-runner/formula_M_(t-1)_S_(t-1).md.

The formula may use four quantities of a state (input sequence and step t; t uniform on 2..9, iid inputs):
    Mp = M_{t-1},  Sp = S_{t-1},  aMp = age of M_{t-1},  aSp = age of S_{t-1},
ages counted back from the current step t (x_{t-a} has age a; both ages are in 1..t).  y = zeta_runner / w_4.

bench(seed): 200,000 test states.  For each, K = 32 fresh states drawn exactly from the population given
(Mp, Sp, aMp, aSp) ("ages", runner_pairs_ages.resample) and given (Mp, Sp) alone ("vals", runner_subsets.resample).
lack(f) = (group mean - f)^2 - (group variance)/K per state: unbiased for E[(E[y | q] - f(q))^2].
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

PAIR = "M_{t-1}, S_{t-1}"
VAR_Y = 16.475
KEEP = ("Mp", "Sp", "aMp", "aSp", "t", "M", "S", "x", "case", "aM", "aS")
CONFIGS = {"S_(t-1) arrived after M_(t-1), at t-1 (aSp = 1)": lambda b: b["aSp"] == 1,
           "S_(t-1) arrived after M_(t-1), earlier (1 < aSp < aMp)": lambda b: (b["aSp"] > 1) & (b["aSp"] < b["aMp"]),
           "S_(t-1) arrived before M_(t-1), M_(t-1) at t-1 (aMp = 1)": lambda b: b["aMp"] == 1,
           "S_(t-1) arrived before M_(t-1), earlier (1 < aMp < aSp)": lambda b: (b["aMp"] > 1) & (b["aSp"] > b["aMp"])}


def data(n, seed, dist="normal"):
    s = states(np.random.default_rng(seed), n, dist)
    return dict(y=y_final(s["X"]), **{k: s[k] for k in KEEP})


def bench(seed=2, n=200_000, K=32, dist="normal"):
    path = HERE / f"bench_sp_seed{seed}.npz"
    if path.exists():
        return dict(np.load(path))
    rng = np.random.default_rng(seed)
    s = states(rng, n, dist)
    out = dict(y=y_final(s["X"]), K=K, **{k: s[k] for k in KEEP})
    out["m_ages"], out["v_ages"], *_ = groups(rng, s, K, lambda r, sb: resample(r, sb, K, PAIR, dist, False), ("Mp", "Sp", "aMp", "aSp"))
    out["m_vals"], out["v_vals"], *_ = groups(rng, s, K, lambda r, sb: resample_values(r, sb, K, ("Mp", "Sp"), dist), ("Mp", "Sp"))
    np.savez_compressed(path, **out)
    return out


def lack(f, b, which="ages"):
    return (b[f"m_{which}"] - f) ** 2 - b[f"v_{which}"] / b["K"]


def scores(f, b, which="ages"):
    """(variance left, scale-free variance left on Sp > 0.2, lack per configuration)."""
    L = lack(f, b, which)
    V = b[f"v_{which}"]
    pos = b["Sp"] > 0.2
    ratio = ((V[pos] + L[pos]) / b["Mp"][pos] ** 2).mean() / (b["y"][pos] / b["Mp"][pos]).var()
    return (V.mean() + L.mean()) / VAR_Y, ratio, {k: ((V[c(b)] + L[c(b)]).mean() * c(b).mean() / VAR_Y) for k, c in CONFIGS.items()}


def best(b, which="ages"):
    pos = b["Sp"] > 0.2
    V = b[f"v_{which}"]
    return V.mean() / VAR_Y, (V[pos] / b["Mp"][pos] ** 2).mean() / (b["y"][pos] / b["Mp"][pos]).var(), \
        {k: V[c(b)].mean() * c(b).mean() / VAR_Y for k, c in CONFIGS.items()}
