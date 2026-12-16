"""Where the coefficients of S_t and S_prev come from: an exact split of the runner coordinate at the event step.

Main-case states (S_t > 0).  At the event step t_e = t - a_new the 13 non-pulse neurons are
    h_te[N] = D (W[N, N] h_(te-1)[N] + W[N, P] h_(te-1)[P] + w[N] x_te),   D = which of them are on at t_e,
so zeta_runner(t_e) = sum over modes m of (l_runner D W[N, N] r_m) zeta_m(t_e - 1)  + pulse part + input part, exactly.
Each part is regressed on (M_t, S_t, S_prev+) per kind of event and gap e (no intercept).  'later' = what the steps
after the event add: zeta(t) / 0.9735^a_new - zeta(t_e).  Output: mode_split_event.txt.  Run: python -B mode_split_event.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[2] / "mechanistic-report" / "hide"))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from runner_given_four import L, ORD, W, w                         # noqa: E402
import modes                                                       # noqa: E402

ORD = np.array(ORD)
P = np.array([4, 5, 9])


def main():
    rng = np.random.default_rng(41)
    X, t = natural(rng, 4_000_000)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    X, q = X[m], {k: v[m] for k, v in q.items()}
    n = len(X)
    H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
    for c in range(10):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
    a_new = np.minimum(q["aM"], q["aS"])
    ce = 9 - a_new                                                 # column of the event step
    hp, he = H[np.arange(n), ce - 1], H[np.arange(n), ce]
    D = (he[:, ORD] > 0).astype(float)
    LD = D * L[None, :]                                            # (n, 13): l_runner restricted to the neurons on
    parts = {}
    for name in modes.NAMES:
        z = hp[:, ORD] @ modes.LEFT[name]
        v = W[np.ix_(ORD, ORD)] @ modes.RIGHT[name]
        c = (LD @ v) * z
        parts[name] = 2 * c.real if modes.IS_COMPLEX[name] else c.real
    parts["pulses"] = LD @ (W[np.ix_(ORD, P)] @ hp[:, P].T).T.T if False else np.einsum("nk,kp,np->n", LD, W[np.ix_(ORD, P)], hp[:, P])
    parts["input"] = (LD @ w[ORD]) * X[np.arange(n), ce]
    zeta_e = he[:, ORD] @ L
    err = np.abs(sum(parts.values()) - zeta_e).max()
    zeta_t = H[:, -1, ORD] @ L
    parts["later"] = zeta_t / 0.97349 ** a_new - zeta_e
    A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0)])
    e = np.abs(q["aM"] - q["aS"])
    out = [f"main case, S_t > 0: {n:,} states; exact split at the event step (largest reconstruction error {err:.1e})",
           "each cell: coefficients on (M_t, S_t, S_prev+) of that part, fitted per kind of event and e", ""]
    names = list(parts)
    for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
        for vi, vname in ((1, "S_t"), (2, "S_prev+"), (0, "M_t")):
            out.append(f"-- {kind}: coefficient of {vname}; rows e, columns: total at t_e, " + ", ".join(names))
            for ee in range(1, 8):
                k = sel & (e == ee)
                if k.sum() < 2000:
                    continue
                cf = [np.linalg.lstsq(A[k], parts[p][k], rcond=None)[0][vi] for p in names]
                tot = np.linalg.lstsq(A[k], zeta_e[k], rcond=None)[0][vi]
                out.append(f"e={ee}: {tot:6.2f} | " + " ".join(f"{x:6.2f}" for x in cf))
            out.append("")
    (HERE / "mode_split_event.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
