"""V = E[Var(y | pair [, ages] [, t])] for the 16 pairs (M_{t-k}, S_{t-j}), k, j = 0..3, by nearest neighbours.

y = zeta_runner / w_4 as in runner_given_four.py; population (sequence, t), inputs iid, t uniform on 2..9.
M_{t-k}, S_{t-j} = largest and second largest of x_0..x_{t-k} and of x_0..x_{t-j}.  Ages are counted back from the
current step t (x_{t-a} has age a).  A value that does not exist (t - k < 0 for M, t - j < 1 for S) is a value of
its own, "undefined", so the population and the rows of the four earlier pairs stay as they were.

Estimator (that of hide/v7_pairs_ages_review/v7_nn.py, which reproduced the exact resampling to 0.003 in V):
every natural state i is matched with its k-th nearest other natural state j that has exactly the same discrete
quantities (the fixed ages, t, which values are defined, and whether the two values are the same input), nearest
in the plane of the two values.  E[(y_i - y_j)^2] / 2 = V + O(distance^2); it is computed for k = 1, 2, 4, 8 and
extrapolated linearly in the mean squared distance to 0.  Groups whose points all coincide (no defined value)
use their exact within-group variance.

Run:  PYTHONUTF8=1 modal run runner_pairs_lags.py   (16 containers, about 10 min; writes runner_pairs_lags_normal.txt)
"""
import sys
from pathlib import Path

import modal
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LAGS = range(4)
KS = (1, 2, 4, 8)
SETS = ("pair alone", "age of its maximum", "age of its runner-up", "both ages", "both ages and t")

image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy==2.3.5", "scipy==1.16.3")
app = modal.App("runner-pairs-lags", image=image)


def states(W, w, ORD, L, dist, n, seed, chunk=1_000_000):
    """t, y and the input matrix by age (column c holds the input of age 9 - c; zeros above t)."""
    age = 9 - np.arange(10)
    out = {"t": [], "y": [], "X": []}
    for ss in np.random.SeedSequence(seed).spawn(n // chunk):
        rng = np.random.default_rng(ss)
        t = rng.integers(2, 10, chunk)
        X = rng.standard_normal((chunk, 10)) if dist == "normal" else rng.uniform(-1, 1, (chunk, 10))
        X = np.where(age <= t[:, None], X, 0.0)
        h = np.zeros((chunk, 16))
        for c in range(10):
            h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
        out["t"].append(t); out["y"].append(h[:, ORD] @ L); out["X"].append(X)   # float64: in float32 values collide and a state can be matched with itself
    return {key: np.concatenate(a) for key, a in out.items()}


def top(X, t, lag, rank):
    """Value and age of the rank-th largest (0 = largest) of x_0..x_{t-lag}; age -1 and value 0 where it does not exist."""
    age = 9 - np.arange(10)
    win = np.where((age >= lag) & (age <= t[:, None]), X, -np.inf)
    col = np.argsort(-win, 1)[:, rank]
    ok = t - lag >= rank
    return np.where(ok, np.take_along_axis(X, col[:, None], 1)[:, 0], 0.0), np.where(ok, 9 - col, -1)


@app.function(cpu=16, memory=32768, timeout=3600)
def estimate_pair(W, w, ORD, L, k, j, dist="normal", millions=20, seed=31):
    from scipy.spatial import cKDTree
    d = states(W, w, ORD, L, dist, millions * 1_000_000, seed)
    t, y, X = d["t"], d["y"], d["X"]
    M, aM = top(X, t, k, 0)
    S, aS = top(X, t, j, 1)
    del X, d
    same = (aM == aS) & (aM >= 0)
    base = same * 4 + (aM >= 0) * 2 + (aS >= 0)
    pts_all = np.column_stack([M, S]).astype(np.float64)
    rows = []
    for use_aM, use_aS, use_t in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)):
        key = ((base * 11 + use_aM * (aM + 1)) * 11 + use_aS * (aS + 1)) * 11 + use_t * t
        order = np.argsort(key, kind="stable")
        cuts = np.flatnonzero(np.diff(key[order])) + 1
        half = np.full((len(y), len(KS)), np.nan); dist2 = np.zeros((len(y), len(KS)))
        for idx in np.split(order, cuts):
            pts = pts_all[idx]
            if np.ptp(pts, 0).max() == 0 and len(idx) > 1:          # no defined value: exact variance
                half[idx] = y[idx].var(ddof=1)
                continue
            if len(idx) <= max(KS):
                continue
            dd, jj = cKDTree(pts).query(pts, k=[q + 1 for q in KS], workers=-1)
            half[idx] = (y[idx][:, None] - y[idx][jj]) ** 2 / 2
            dist2[idx] = dd ** 2
        ok = np.isfinite(half[:, 0])
        v, m2 = half[ok].mean(0), dist2[ok].mean(0)
        rows.append(dict(k=k, j=j, sets=(use_aM, use_aS, use_t), v=v, se=half[ok, 0].std() / np.sqrt(ok.sum()),
                         m2=m2, extrap=np.polyfit(m2, v, 1)[1], used=ok.mean()))
    return rows, y.var()


@app.local_entrypoint()
def main(dist: str = "normal"):
    sys.path.insert(0, str(HERE))
    from runner_given_four import L, ORD, W, w
    jobs = [(W, w, np.array(ORD), L, k, j, dist) for k in LAGS for j in LAGS]
    res = list(estimate_pair.starmap(jobs))
    var = res[0][1]
    name = lambda k, j: f"$M_{{{'t' if k == 0 else f't-{k}'}}}$, $S_{{{'t' if j == 0 else f't-{j}'}}}$"
    lines = [f"inputs iid {dist}; 20,000,000 natural states (same in every container); Var(y) = {var:.4f}",
             "V extrapolated to distance 0; the last table has the raw nearest-neighbour values for k = 1, 2, 4, 8", ""]
    for what in ("percent", "V"):
        lines += ["| pair | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
        for rows, _ in res:
            r0 = rows[0]
            cells = [f"{100 * r['extrap'] / var:.1f}%" if what == "percent" else f"{r['extrap']:.3f}" for r in rows]
            lines.append(f"| {name(r0['k'], r0['j'])} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["| pair | set | extrapolated | k = 1 | s.e. | k = 2 | k = 4 | k = 8 | mean sq. distance k = 1..8 | used |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rows, _ in res:
        for s, r in zip(SETS, rows):
            lines.append(f"| {name(r['k'], r['j'])} | {s} | {r['extrap']:.4f} | {r['v'][0]:.4f} | {r['se']:.4f} | "
                         + " | ".join(f"{a:.4f}" for a in r["v"][1:]) + " | " + " ".join(f"{a:.1e}" for a in r["m2"]) + f" | {r['used']:.5f} |")
    text = "\n".join(lines)
    print(text)
    (HERE / f"runner_pairs_lags_{dist}.txt").write_text(text + "\n", encoding="utf-8")
