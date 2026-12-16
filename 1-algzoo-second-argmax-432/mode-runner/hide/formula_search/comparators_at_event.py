"""Main case (S_t > 0): which comparators (neurons 1, 6, 7, 8) are on at the step of the last event, by kind of event and
gap e, and whether the coefficients of S_t and S_prev differ between states with all comparators off and the rest.

Last event = arrival of the newer of M_t, S_t, at step t - a_new.  Per (kind, e): share of states with 0..4 comparators
on at that step; then the per-(kind, e) fit  zeta ~ 0.9735^a_new (c_M M_t + c_S S_t + c_P S_prev+)  separately for
'all off' and 'some on'.  Output: comparators_at_event.txt.   Run: python -B comparators_at_event.py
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

COMP = [1, 6, 7, 8]


def run_all(X):
    h = np.zeros((len(X), 16))
    H = np.zeros((len(X), 10, 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
        H[:, c] = h
    return H


def main():
    out = ["main case, S_t > 0, 4M natural states. Columns: share of states with 0, 1, 2, 3, 4 comparators on at the event step",
           "then coefficients (c_M, c_S, c_P) of zeta = 0.9735^a_new (c_M M + c_S S + c_P S_prev+), fitted separately for",
           "states with all four comparators off and with some on (share of states in brackets)", ""]
    rng = np.random.default_rng(31)
    X, t = natural(rng, 4_000_000)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    X, t, q = X[m], t[m], {k: v[m] for k, v in q.items()}
    H = run_all(X)
    y = H[:, -1][:, ORD] @ L
    a_new = np.minimum(q["aM"], q["aS"])
    col_event = 9 - a_new                                          # column of the event step (column c holds age 9 - c)
    on = (H[np.arange(len(X)), col_event][:, COMP] > 0).sum(1)
    e = np.abs(q["aM"] - q["aS"])
    A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0)]) * (0.97349 ** a_new)[:, None]
    for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
        out.append(f"-- {kind}")
        for ee in range(1, 8):
            k = sel & (e == ee)
            if k.sum() < 2000:
                continue
            dist = np.bincount(on[k], minlength=5) / k.sum()
            row = f"e={ee} ({k.sum():>7,}): on " + " ".join(f"{d:.2f}" for d in dist)
            for lab, kk in (("all off", k & (on == 0)), ("some on", k & (on > 0))):
                if kk.sum() > 500:
                    beta = np.linalg.lstsq(A[kk], y[kk], rcond=None)[0]
                    row += f" | {lab} ({kk.sum() / k.sum():.2f}): " + " ".join(f"{b:5.2f}" for b in beta)
            out.append(row)
    (HERE / "comparators_at_event.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
