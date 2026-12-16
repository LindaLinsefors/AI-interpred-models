"""The comparator piece of the event-step split (formula_main_case.md, section 4) in terms of comparator thresholds.

Comparator n (1, 6, 7, 8) has input weight w_n < 0 and pre-activation  w_n x_te + W[n,:] h_(te-1) = |w_n| (theta_n - x_te),
theta_n = W[n,:] h_(te-1) / |w_n|, so it is on iff x_te < theta_n.  Its contribution when off is
    -l_n * pre_n = g_n (x_te - theta_n),   g_n = l_n |w_n|.
Checks: (1) the piece equals sum over off comparators of g_n (x - theta_n); (2) at overtakings with all four off the
x-terms cancel (sum g_n ~ 0), leaving -sum g_n theta_n, a weighted difference of thresholds fixed by the previous state;
(3) regressions of each theta_n on (S_t, S_prev+) at the event step (overtakings: S_t = previous maximum).
Output: comparator_thresholds.txt.   Run: python -B comparator_thresholds.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from runner_given_four import L, ORD, W, w                         # noqa: E402

ORD = list(ORD)
COMP = [1, 6, 7, 8]


def main():
    X, t = natural(np.random.default_rng(83), 3_000_000)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    X, q = X[m], {k: v[m] for k, v in q.items()}
    n = len(X)
    H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
    a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"])
    ce = 9 - a_new
    hp = H[np.arange(n), ce - 1]; x = X[np.arange(n), ce]
    lidx = {u: ORD.index(u) for u in COMP}
    g = np.array([L[lidx[u]] * abs(w[u]) for u in COMP])
    theta = np.stack([hp @ W[u] / abs(w[u]) for u in COMP], 1)                  # (n, 4)
    off = x[:, None] > theta
    piece = (off * g * (x[:, None] - theta)).sum(1)
    pre = np.stack([w[u] * x + hp @ W[u] for u in COMP], 1)
    piece_direct = -(np.where(pre < 0, pre, 0) * np.array([L[lidx[u]] for u in COMP])).sum(1)
    out = [f"main case, S_t > 0: {n:,} states",
           f"g_n = l_n |w_n| for comparators 1, 6, 7, 8: {np.round(g, 3)}; sum {g.sum():.3f}",
           f"check: largest |piece - sum_off g_n (x - theta_n)| = {np.abs(piece - piece_direct).max():.1e}", ""]
    ovt = q["aM"] < q["aS"]
    alloff = off.all(1)
    T = -(theta * g).sum(1)
    k = ovt & alloff
    out.append(f"overtakings with all four comparators off ({k.sum():,} states): piece = (sum g) x - sum g theta; "
               f"sd of (sum g) x = {np.std(g.sum() * x[k]):.3f}, sd of the piece = {np.std(piece[k]):.3f}")
    A = np.column_stack([q["S"], np.maximum(q["Sv"], 0)])
    out += ["", "thresholds theta_n at the event step regressed on (S_t, S_prev+), per kind and e (no intercept)"]
    for kind, sel in (("overtaking (S_t = previous maximum)", ovt), ("new runner-up (M_t = maximum, S_t = new input)", ~ovt)):
        out.append(f"-- {kind}: e | " + " | ".join(f"theta_{u} on S_t, S_prev+" for u in COMP) + " | -sum g theta on S_t, S_prev+")
        for ee in range(1, 8):
            kk = sel & (e == ee)
            if kk.sum() < 2000:
                continue
            AA = A[kk] if "overtaking" in kind else np.column_stack([q["M"][kk], np.maximum(q["Sv"][kk], 0)])
            cells = []
            for j in range(4):
                b = np.linalg.lstsq(AA, theta[kk, j], rcond=None)[0]
                cells.append(f"{b[0]:5.2f} {b[1]:5.2f}")
            b = np.linalg.lstsq(AA, T[kk], rcond=None)[0]
            out.append(f"e={ee} | " + " | ".join(cells) + f" | {b[0]:5.2f} {b[1]:5.2f}")
        if "new runner-up" in kind:
            out.append("   (for new runner-ups the regressors are M_t and S_prev+: the state before the event holds M_t and S_prev)")
    (HERE / "comparator_thresholds.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
