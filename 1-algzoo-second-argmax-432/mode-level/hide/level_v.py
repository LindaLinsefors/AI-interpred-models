"""Substitute zeta_level(t) <- v * w4 * max(M_{t-1}, 0) at one random step t, run on.
Fit v (one scalar) by minimising the mean CE loss on a training set, then evaluate on a fresh test set.
Output: level_v.txt beside this script.  About 2 min locally."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "mechanistic-report" / "hide"))
import numpy as np
from scipy.optimize import minimize_scalar
from modes import *

wl, rl, w4 = np.real(LEFT["level"]), np.real(RIGHT["level"]), w[4]


def run_subst(x, ts, v, clip):
    """Logits after the substitution at step ts[b] (v=None: no substitution)."""
    h = np.zeros((len(x), N)); Mprev = np.full(len(x), -np.inf)
    for t in range(T):
        h = np.maximum(x[:, t, None] * w + h @ W.T, 0)
        s = ts == t
        if v is not None and s.any():
            ho = h[s][:, ORD]
            ho += np.outer(v * w4 * np.maximum(Mprev[s], 0) - ho @ wl, rl)
            hs = h[s]; hs[:, ORD] = np.maximum(ho, 0) if clip else ho; h[s] = hs
        Mprev = np.maximum(Mprev, x[:, t])
    return h @ U.T


def score(lg, y):
    lp = lg - lg.max(1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    return lg.argmax(1) == y, -lp[np.arange(len(y)), y]


def data(n, seed, dist):
    x = sample(n, seed, dist)
    return x, second_argmax(x), np.random.default_rng(seed + 1).integers(0, T, n)


lines = []
def out(s=""):
    print(s); lines.append(s)

for dist in ["normal", "uniform"]:
    xtr, ytr, ttr = data(300_000, 11, dist)
    xte, yte, tte = data(1_000_000, 21, dist)
    a0, l0 = score(run_subst(xte, tte, None, False), yte)
    out(f"{dist}: baseline acc {a0.mean():.4f}  CE {l0.mean():.4f}")
    for clip in [False, True]:
        fit = minimize_scalar(lambda v: score(run_subst(xtr, ttr, v, clip), ytr)[1].mean(),
                              bounds=(0.8, 1.1), method="bounded", options={"xatol": 1e-4})
        for name, v in [("fitted", fit.x), ("0.936", 0.936)]:
            a, l = score(run_subst(xte, tte, v, clip), yte)
            out(f"  {'clip' if clip else 'noclip'} v={v:.4f} ({name}): acc {a.mean():.4f} "
                f"({100 * (a.mean() - a0.mean()):+.2f} pp)  CE {l.mean():.4f} ({l.mean() - l0.mean():+.4f})"
                f"  fixed {np.mean(~a0 & a):.4f} broken {np.mean(a0 & ~a):.4f}")
            out("    by t (pp): " + " ".join(f"{100 * (a[tte == t].mean() - a0[tte == t].mean()):+.2f}"
                                          for t in range(T)))
    out()

(HERE / "level_v.txt").write_text("\n".join(lines), encoding="utf-8")
