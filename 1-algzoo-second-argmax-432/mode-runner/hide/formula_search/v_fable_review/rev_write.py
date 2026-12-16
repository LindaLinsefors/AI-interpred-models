"""Reviewer check: exact split of the runner coordinate at the event step by WHICH NEURONS ARE OFF.
zeta(t_e) = l.D.pre,  pre = W[N,:] h_(te-1) + w[N] x_te  (13 non-pulse neurons N, D = on/off at t_e), and l is a left
eigenvector of W[N,N], so
   zeta(t_e) = 0.9735 zeta(t_e - 1) + l.W[N,P] h_(te-1)[P] + (l.w[N]) x_te  - sum_{n off} l[n] pre[n].
The last sum is split into comparators (1, 6, 7, 8) and wave neurons.  Each piece is regressed on (M_t, S_t, S_prev+)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
FS = Path(r"c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search")
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent))
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402

ORD = np.array(ORD); P = np.array([4, 5, 9]); COMP = [1, 6, 7, 8]
isc = np.isin(ORD, COMP)
rng = np.random.default_rng(979)
X, t = natural(rng, 3_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main")
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X)
H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
a_new = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"])
ce = 9 - a_new
hp, he, x = H[np.arange(n), ce - 1], H[np.arange(n), ce], X[np.arange(n), ce]
pre = hp @ W[ORD].T + x[:, None] * w[ORD]
off = pre <= 0
zeta_e, zeta_p = he[:, ORD] @ L, hp[:, ORD] @ L
lam = (L @ W[np.ix_(ORD, ORD)]) / L
print("eigenvalue check (min, max of l W / l):", lam.min().round(5), lam.max().round(5))
parts = {
    "carry 0.9735 zeta(te-1)": lam.mean() * zeta_p,
    "pulses": hp[:, P] @ (L @ W[np.ix_(ORD, P)]),
    "input, all on": (L @ w[ORD]) * x,
    "comparators off": -((off & isc) * pre) @ L,
    "wave neurons off": -((off & ~isc) * pre) @ L,
}
print("largest reconstruction error:", np.abs(sum(parts.values()) - zeta_e).max())
A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0)])
names = list(parts)
for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
    for vi, vname in ((1, "S_t"), (2, "S_prev+"), (0, "M_t")):
        print(f"-- {kind}: coefficient of {vname}; e, total at t_e | " + " | ".join(names))
        for ee in range(1, 8):
            k = sel & (e == ee)
            cf = [np.linalg.lstsq(A[k], parts[p][k], rcond=None)[0][vi] for p in names]
            tot = np.linalg.lstsq(A[k], zeta_e[k], rcond=None)[0][vi]
            print(f"e={ee}: {tot:6.2f} | " + " ".join(f"{c:6.2f}" for c in cf))
# per-state: how much of the event-step change is the comparators' piece?
d = zeta_e - parts["carry 0.9735 zeta(te-1)"]
for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
    for ee in (3, 5, 7):
        k = sel & (e == ee)
        r = [np.var(d[k] - parts[p][k]) / np.var(d[k]) for p in ("comparators off", "wave neurons off", "pulses")]
        print(f"{kind} e={ee}: variance of the change left after removing the comparators' piece {r[0]:.2f}, the wave neurons' {r[1]:.2f}, the pulses' {r[2]:.2f}")
