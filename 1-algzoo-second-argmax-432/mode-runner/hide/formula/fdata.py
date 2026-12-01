"""Shared data and scoring for a formula for the runner coordinate (mode-runner/formula_M_(t-1)_S_t.md).

The formula may use four quantities of a state (input sequence and step t; t uniform on 2..9, iid inputs):
    Mp = M_{t-1},  S = S_t,  aMp = age of M_{t-1},  aS = age of S_t.
Ages are counted back from the current step t: the input x_{t-a} has age a, so aMp is in 1..t and aS in 0..t.
y = zeta_runner / w_4.

bench(dist): 200,000 test states (seed 2).  For each, K = 32 fresh states are drawn from the population given
(Mp, S, aMp, aS) ("ages") and K = 32 given (Mp, S) alone ("vals"), by exact resampling (runner_pairs_ages.py,
runner_subsets.py).  The mean of a group estimates the best prediction E[y | q], its variance the part that no
formula of q can explain.  lack(f) = (group mean - f)^2 - (group variance)/K per state; its mean is an unbiased
estimate of E[(E[y | q] - f(q))^2], the distance of the formula from the best prediction.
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

PAIR = "M_{t-1}, S_t"
VAR_Y = {"normal": 16.475, "uniform": 5.1154}               # variance of y over 4,000,000 states (runner_given_four.txt)
KEEP = ("Mp", "S", "aMp", "aS", "t", "M", "Sp", "x", "case", "aM", "aSp")
CONFIGS = {"x_t new maximum (aS = aMp)": lambda b: b["aS"] == b["aMp"],
           "x_t new runner-up (aS = 0)": lambda b: b["aS"] == 0,
           "S_t arrived after M_{t-1} (0 < aS < aMp)": lambda b: (b["aS"] > 0) & (b["aS"] < b["aMp"]),
           "S_t arrived before M_{t-1} (aS > aMp)": lambda b: b["aS"] > b["aMp"]}


def data(n, seed, dist="normal"):
    """n natural states: the four quantities, y, and other quantities for diagnosis (T = third largest of x_0..x_t)."""
    s = states(np.random.default_rng(seed), n, dist)
    return dict(y=y_final(s["X"]), T=s["top_val"][:, 2], **{k: s[k] for k in KEEP})


def bench(dist="normal", n=200_000, K=32, seed=2):
    path = HERE / f"bench_{dist}.npz"
    if path.exists():
        return dict(np.load(path))
    rng = np.random.default_rng(seed)
    s = states(rng, n, dist)
    out = dict(y=y_final(s["X"]), T=s["top_val"][:, 2], K=K, **{k: s[k] for k in KEEP})
    out["m_ages"], out["v_ages"], *_ = groups(rng, s, K, lambda r, sb: resample(r, sb, K, PAIR, dist, False), ("Mp", "S", "aMp", "aS"))
    out["m_vals"], out["v_vals"], *_ = groups(rng, s, K, lambda r, sb: resample_values(r, sb, K, ("Mp", "S"), dist), ("Mp", "S"))
    np.savez_compressed(path, **out)
    return out


def lack(f, b, which="ages"):
    return (b[f"m_{which}"] - f) ** 2 - b[f"v_{which}"] / b["K"]


def report(f, b, label, which="ages", dist="normal", by_config=True):
    """One line per subset: share, best possible variance left, lack of fit, variance left by the formula."""
    var = VAR_Y[dist]
    rows = [("all states", np.ones(len(f), bool))] + ([(k, c(b)) for k, c in CONFIGS.items()] if by_config else [])
    print(f"\n{label}   (compared with the best function of {'M_(t-1), S_t and their ages' if which == 'ages' else 'M_(t-1), S_t'})")
    print(f"  {'subset':42s} {'share':>6s} {'best: V':>8s} {'lack of fit':>16s} {'formula: V + lack':>18s} {'left, best':>11s} {'left, formula':>14s}")
    for name, g in rows:
        V, L = b[f"v_{which}"][g].mean(), lack(f, b, which)[g]
        print(f"  {name:42s} {g.mean():6.3f} {V:8.4f} {L.mean():9.4f} ± {L.std() / np.sqrt(g.sum()):.4f} {V + L.mean():18.4f}"
              f" {V * g.mean() / var:10.2%} {(V + L.mean()) * g.mean() / var:13.2%}")
    return lack(f, b, which).mean()
