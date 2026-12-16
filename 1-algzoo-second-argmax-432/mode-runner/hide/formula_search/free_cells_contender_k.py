"""W13 (Runner, 2026-12-12): as free_cells_contender.py, but with neuron 5's threshold from equations 5, 6, 11 of
network-overview/report.md (Juniper): theta_5(k) = 10.157 [0.0127 * 0.9735^k (2.1 M + 6.9 S) - 0.0287 * 0.936 M] for an input
arriving k steps after the event (k = 1..a_new), features summed over those inputs.
Original W11 docstring: free per cell with two extra features for later inputs that make neuron 5 fire (contenders).
Every input after the event is below S_t; given that, the expected excess over neuron 5 threshold (about 0.75 S_t) per input is
c(S) = E[(x - 0.75 S)+ | x < S], and the chance of one is p(S) = P(x > 0.75 S | x < S) (N(0,1) inputs).  Added per cell: c(S), S p(S).
If the gap between free per cell and best possible closes, the non-linearity is the contenders.

Cell = (a(M_t), a(S_t)), or (a(M_t), a(S_t), a(S_prev)) with a(S_prev) = 0 where S_prev <= 0 (as in fs_main.quantities).
In each cell zeta ~ c_M M_t + c_S S_t + c_P S_prev+, least squares.  Fit 8M states (seed 51), test 8M (seed 52).
Compare with best_possible_sv_bye.txt and best_possible_sv_age_bye.txt (best possible without / with the age).
Output: free_cells_contender.txt.   Run: python -B free_cells_contender.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural, y_final                      # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402
from scipy.stats import norm                                # noqa: E402


def contender_k(S, M, a_new):
    c = np.zeros_like(S); pp = np.zeros_like(S); PS = norm.cdf(S)
    for k in range(1, 10):
        lo = np.minimum(10.157 * (0.0127 * 0.9735 ** k * (2.1 * M + 6.9 * S) - 0.0287 * 0.936 * M), S)
        on = a_new >= k
        c += on * (norm.pdf(lo) - norm.pdf(S) - lo * (PS - norm.cdf(lo))) / PS
        pp += on * S * (PS - norm.cdf(lo)) / PS
    return c, pp


def contender(S):
    lo = 0.75 * S
    PS = norm.cdf(S)
    # E[(x - lo) 1[lo < x < S]] = (pdf(lo) - pdf(S)) - lo (cdf(S) - cdf(lo))
    num = norm.pdf(lo) - norm.pdf(S) - lo * (PS - norm.cdf(lo))
    return num / PS, S * (PS - norm.cdf(lo)) / PS


def collect(seed):
    st = {}
    for s in np.random.SeedSequence(seed).spawn(8):
        X, t = natural(np.random.default_rng(s), 1_000_000)
        y = y_final(X, W, w, np.array(ORD), L)
        q = F.quantities(X, t)
        m = F.mask(q, "main")
        cS, pS = contender_k(q["S"], q["M"], np.minimum(q["aM"], q["aS"]))
        A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0), cS, pS])[m]
        yc = y[m]
        for lab, cell in (("plain", (q["aM"] * 10 + q["aS"])[m] * 10),):
            for c in np.unique(cell):
                k = cell == c
                e = st.setdefault((lab, int(c)), [0, 0, 0.0, 0, 0.0])
                e[0] = e[0] + A[k].T @ A[k]; e[1] = e[1] + A[k].T @ yc[k]; e[2] += yc[k] @ yc[k]; e[3] += k.sum(); e[4] += yc[k].sum()
    return st


fit, test = collect(51), collect(52)


def left(lab, keep, idx):
    rss = yy = sy = nn = 0.0
    for (l, c), s in test.items():
        if l != lab or not keep(c // 10):
            continue
        g = fit.get((l, c))
        beta = np.zeros(len(idx))
        if g is not None and g[3] >= 20:
            beta = np.linalg.lstsq(g[0][np.ix_(idx, idx)] + 1e-9 * np.eye(len(idx)), g[1][idx], rcond=None)[0]
        rss += s[2] - 2 * beta @ s[1][idx] + beta @ s[0][np.ix_(idx, idx)] @ beta; yy += s[2]; sy += s[4]; nn += s[3]
    return rss / (yy - sy ** 2 / nn)


out = ["main case, S_t > 0: free per cell, variance left within the group on the test set: M, S, S_prev+ | + contender terms with theta_5(k)"]
for kn, kf in (("new runner-up", lambda c: c % 10 < c // 10), ("overtaking", lambda c: c // 10 < c % 10)):
    out.append(f"{kn}, all: {left('plain', kf, [0, 1, 2]):.3%} | {left('plain', kf, [0, 1, 2, 3, 4]):.3%}")
    for ee in range(1, 8):
        keep = lambda c, ee=ee: kf(c) and abs(c // 10 - c % 10) == ee
        out.append(f"{kn}, e={ee}: {left('plain', keep, [0, 1, 2]):.3%} | {left('plain', keep, [0, 1, 2, 3, 4]):.3%}")
(HERE / "free_cells_contender_k.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
