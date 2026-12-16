"""W2 (Runner, 2026-12-12): does the comparators' kink close the gap between free per cell (linear in M_t, S_t, S_prev+
in each age cell, 0.64%) and the best possible (0.51%)?

At the event step comparator n writes kappa_n (x - theta_n)_+ (x = the arriving input); neuron 5 writes again two
steps later from the comparators that stayed on, i.e. in (theta_n - x)_+, the same kink.  theta_n is linear in the
state before the event; as a function of allowed values, theta_hat_n = a_n(e) M_old + b_n(e) S_prev+ (regression
per gap e on a separate sample, R2 0.95-1.00).  Added per cell: k_n = (x - theta_hat_n)_+, n = 1, 6, 7, 8.
Also, as a reference that uses more than the allowed values: the same with the true theta_n.
Fit on 8M states (seed 51), scored on 8M others (seed 52).  Output: kink_cells.txt.  Run: python -B kink_cells.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402

ORD = np.array(ORD); COMP = [1, 6, 7, 8]
from scipy.stats import norm                                # noqa: E402


def contender(S):
    """Later inputs are below S_t: expected excess over neuron 5's threshold 0.75 S, and S times its chance (free_cells_contender.py)."""
    lo = 0.75 * S; PS = norm.cdf(S)
    return (norm.pdf(lo) - norm.pdf(S) - lo * (PS - norm.cdf(lo))) / PS, S * (PS - norm.cdf(lo)) / PS

WN = (W[COMP] / np.abs(w[COMP])[:, None]).T


def states(rng, n):
    X, t = natural(rng, n)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    X, q = X[m], {k: v[m] for k, v in q.items()}
    H = np.zeros((len(X), 10, 16)); h = np.zeros((len(X), 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
    r = np.arange(len(X))
    a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"])
    nru = q["aS"] < q["aM"]
    Mold = np.where(nru, q["M"], q["S"]); Sp = np.maximum(q["Sv"], 0)
    x = X[r, 9 - a_new]
    theta = H[r, 8 - a_new] @ WN
    y = H[:, 9][:, ORD] @ L
    return dict(y=y, M=q["M"], S=q["S"], Sp=Sp, Mold=Mold, x=x, theta=theta, e=e, nru=nru,
                cell=q["aM"] * 10 + q["aS"])


# theta_hat coefficients per e from a separate sample
d0 = states(np.random.default_rng(50), 1_000_000)
AB = {}
for ee in range(1, 8):
    k = d0["e"] == ee
    AB[ee] = np.linalg.lstsq(np.column_stack([d0["Mold"][k], d0["Sp"][k]]), d0["theta"][k], rcond=None)[0]


def features(d):
    base = np.column_stack([d["M"], d["S"], d["Sp"]])
    th_hat = np.zeros_like(d["theta"])
    for ee in range(1, 8):
        k = d["e"] == ee
        th_hat[k] = np.column_stack([d["Mold"][k], d["Sp"][k]]) @ AB[ee]
    return np.column_stack([base, np.maximum(d["x"][:, None] - th_hat, 0), np.maximum(d["x"][:, None] - d["theta"], 0), *contender(d["S"]), norm.pdf(d["S"]), d["S"] * norm.cdf(d["S"]), norm.pdf(d["Sp"]), d["Sp"] * norm.cdf(d["Sp"]), np.ones_like(d["S"]),
                            d["M"] ** 2, d["S"] ** 2, d["Sp"] ** 2, d["M"] * d["S"], d["M"] * d["Sp"], d["S"] * d["Sp"]])


SETS = {"free per cell (M_t, S_t, S_prev+)": [0, 1, 2], "+ kinks at theta_hat (allowed values only)": [0, 1, 2, 3, 4, 5, 6],
        "+ kinks at the true theta (uses the state)": [0, 1, 2, 7, 8, 9, 10],
        "+ kinks at theta_hat + contender terms c(S), S p(S)": [0, 1, 2, 3, 4, 5, 6, 11, 12],
        "+ kinks at theta_hat + generic pdf(S), S cdf(S)": [0, 1, 2, 3, 4, 5, 6, 13, 14],
        "+ kinks at theta_hat + pdf(S_prev+), S_prev+ cdf(S_prev+)": [0, 1, 2, 3, 4, 5, 6, 15, 16],
        "+ kinks + both pairs": [0, 1, 2, 3, 4, 5, 6, 13, 14, 15, 16],
        "+ constant (Juniper)": [0, 1, 2, 17],
        "+ constant + kinks": [0, 1, 2, 17, 3, 4, 5, 6],
        "+ constant + six quadratics": [0, 1, 2, 17, 18, 19, 20, 21, 22, 23],
        "+ constant + six quadratics + kinks": [0, 1, 2, 17, 18, 19, 20, 21, 22, 23, 3, 4, 5, 6]}


def collect(seed):
    st = {}
    for s in np.random.SeedSequence(seed).spawn(8):
        d = states(np.random.default_rng(s), 1_000_000)
        A, y = features(d), d["y"]
        for c in np.unique(d["cell"]):
            k = d["cell"] == c
            e = st.setdefault(int(c), [0, 0, 0.0, 0, 0.0])
            e[0] = e[0] + A[k].T @ A[k]; e[1] = e[1] + A[k].T @ y[k]; e[2] += y[k] @ y[k]; e[3] += k.sum(); e[4] += y[k].sum()
    return st


fit, test = collect(51), collect(52)
out = ["main case, S_t > 0: variance left within the subset (fit / test)"]
GROUPS = [("all", lambda c: True), ("new runner-up", lambda c: c % 10 < c // 10), ("overtaking", lambda c: c // 10 < c % 10)]
GROUPS += [(f"{kn}, e={ee}", (lambda ee, k: lambda c: abs(c // 10 - c % 10) == ee and k(c))(ee, kf))
           for kn, kf in (("new runner-up", lambda c: c % 10 < c // 10), ("overtaking", lambda c: c // 10 < c % 10)) for ee in range(1, 8)]
for name, keep in GROUPS:
    for lab, idx in SETS.items():
        res = []
        for st in (fit, test):
            rss = yy = sy = nn = 0.0
            for c, s in st.items():
                if not keep(c):
                    continue
                G, b = fit[c][0][np.ix_(idx, idx)], fit[c][1][idx]
                beta = np.linalg.lstsq(G + 1e-9 * np.eye(len(idx)), b, rcond=None)[0]
                rss += s[2] - 2 * beta @ s[1][idx] + beta @ s[0][np.ix_(idx, idx)] @ beta; yy += s[2]; sy += s[4]; nn += s[3]
            res.append(rss / (yy - sy ** 2 / nn))
        out.append(f"{name:20s} {lab}: {res[0]:.3%} / {res[1]:.3%}")
out.append("best possible with M_t, S_t, S_prev+ and ages (best_possible_sv.txt): all 0.513%, new runner-up 0.446%, overtaking 0.580%")
(HERE / "kink_cells.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
