"""Best possible variance left in each case: V = E[Var(y | allowed quantities)] by exact conditional resampling.

Special cases: the allowed quantities (M_t, M_{t-1}, M_{t-2}, S_t, S_{t-1}, S_{t-2}, x_t, x_{t-1} and the ages of the
first six) are all functions of q = (M_{t-2}, its age, S_{t-2}, its age, x_{t-1}, x_t), and q is a function of them.
  Given q with t >= 3: P(t) ~ F(S_{t-2})^(t-3) on t >= max(3, both ages); the other t - 3 inputs of x_0..x_{t-2} iid
  below S_{t-2}.  With t = 2 (S_{t-2} does not exist) the whole sequence is fixed, so the variance is 0.
Main case (a_M, a_S > 1): given M_t, S_t and their ages, P(t) ~ F(S_t)^(t-1) on t >= max(a_M, a_S); the other t - 1
  inputs (x_t, x_{t-1} among them) iid below S_t.
Groups of K = 32 fresh states; the mean unbiased within-group variance over the groups estimates V.  Checks: the
fixed quantities and the case are unchanged in every drawn state; the drawn states' means of t and y agree with the
natural states (z).
Run:  python -B best_possible.py > best_possible.txt        (about 3 min)
      python -B best_possible.py pos > best_possible_pos.txt   (only states with S_t > 0, Linda 12-10; S_t is fixed in
      every case, so the drawn states keep S_t > 0)
      python -B best_possible.py pos two > best_possible_pos_two.txt   (every case given only M_t, S_t and their
      two ages, with the main case's sampler: Juniper's like-for-like check, 12-10)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import AGE, CASES, natural, quantities, y_final   # noqa: E402

TT = np.arange(10)
TWO = False


def draw_t(rng, cut, power0, lo, K):
    """t on lo..9 with P(t) ~ F(cut)^(t - power0), K draws per row."""
    w = np.where(TT >= lo[:, None], ndtr(cut)[:, None] ** np.clip(TT - power0, 0, None), 0.0)
    c = np.cumsum(w, 1)
    u = rng.random((len(cut), K, 1)) * c[:, None, -1:]
    return (u >= c[:, None, :]).sum(-1)


def resample(rng, q, case, K):
    n = len(q["t"])
    rep = lambda v: np.repeat(v[:, None], K, 1)
    if case == 6 or TWO:
        cut, pins = q["S"], [(q["aM"], q["M"]), (q["aS"], q["S"])]
        t = draw_t(rng, cut, 1, np.maximum(2, np.maximum(q["aM"], q["aS"])), K)   # t >= 2 in the population
    else:
        # S_{t-2} first: at t = 2 it does not exist and its stand-in age is that of M_{t-2}, which must win
        cut, pins = q["Spp"], [(q["aSpp"], q["Spp"]), (q["aMpp"], q["Mpp"]), (np.ones(n, int), q["x1"]), (np.zeros(n, int), q["x0"])]
        t = draw_t(rng, cut, 3, np.maximum(3, np.maximum(q["aMpp"], q["aSpp"])), K)
        t = np.where(rep(q["t"] == 2), 2, t)
    X = ndtri(rng.random((n, K, 10)) * ndtr(cut)[:, None, None])
    if case != 6 and not TWO:                                        # t = 2: x_0 = M_{t-2}, x_1, x_2 all fixed
        X[q["t"] == 2] = 0.0
    X[AGE > t[..., None]] = 0.0
    for age, v in pins:
        np.put_along_axis(X, (9 - rep(age))[..., None], rep(v)[..., None], -1)
    return X.reshape(-1, 10), t.ravel()


FIXED = {6: ("M", "S", "aM", "aS", "case"), "special": ("Mpp", "Spp", "aMpp", "aSpp", "x0", "x1", "case", "M", "S", "Mp", "Sp",
                                                        "aM", "aS", "aMp", "aSp")}

if __name__ == "__main__":
    from runner_given_four import L, ORD, W, w
    rng = np.random.default_rng(7)
    X, t = natural(rng, 4_000_000)
    q = quantities(X, t)
    y = y_final(X, W, w, ORD, L)
    pos = "pos" in sys.argv[1:]
    TWO = "two" in sys.argv[1:]
    keep = q["S"] > 0 if pos else np.ones(len(y), bool)
    var_all = y[keep].var()
    K, G = 32, 100_000
    print(f"natural states: 4,000,000{' with S_t > 0: ' + format(keep.sum(), ',') if pos else ''}, Var(y) = {var_all:.4f};  groups of K = {K}")
    print("\n| case | share of states | groups | V | s.e. | variance left within the case | share of the total variance | "
          "check: largest change of a fixed quantity | check: z of t | z of y |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    total = 0.0
    for c, name in enumerate(CASES):
        m = np.flatnonzero((q["case"] == c) & keep)
        sel = m[:G]
        qc = {k: v[sel] for k, v in q.items()}
        Xr, tr = resample(rng, qc, c, K)
        qr = quantities(Xr, tr)
        yr = y_final(Xr, W, w, ORD, L).reshape(len(sel), K)
        moved = max(np.abs(qr[k].reshape(len(sel), K) - qc[k][:, None]).max() for k in FIXED[6 if (c == 6 or TWO) else "special"])
        v = yr.var(1, ddof=1)
        V, se = v.mean(), v.std() / np.sqrt(len(v))
        var_c = y[m].var()
        share = len(m) / keep.sum()
        z = lambda a, b: (a.mean(1) - b).mean() / ((a.mean(1) - b).std() / np.sqrt(len(b)))
        zt, zy = z(tr.reshape(len(sel), K).astype(float), qc["t"].astype(float)), z(yr, y[sel])
        total += V * share / var_all
        print(f"| {name} | {share:.4f} | {len(sel):,} | {V:.4f} | {se:.4f} | {V / var_c:.3%} | {V * share / var_all:.3%} | {moved:.1e} | {zt:+.2f} | {zy:+.2f} |", flush=True)
    print(f"\nsum over the cases: {total:.3%} of the total variance")
