"""Reviewer check: do the coefficients of equation 1 stay fixed after a_new = 2?  Per (kind, e, a_new) cell:
zeta / 0.9735^a_new regressed on (M_t, S_t, S_prev+), with standard errors.  Also e = 1 share of states."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
FS = Path(r"c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search")
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent))
import fs_main as F                                         # noqa: E402
from fs_common import natural, y_final                      # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402

rows = {}
for s in np.random.SeedSequence(977).spawn(6):
    X, t = natural(np.random.default_rng(s), 1_000_000)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    y = y_final(X, W, w, np.array(ORD), L)[m]
    q = {k: v[m] for k, v in q.items()}
    an = np.minimum(q["aM"], q["aS"]); e = np.abs(q["aM"] - q["aS"]); o = q["aM"] < q["aS"]
    A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0)])
    yn = y / 0.97349 ** an
    key = o * 100 + e * 10 + an
    for k in np.unique(key):
        s_ = key == k
        r = rows.setdefault(int(k), [np.zeros((3, 3)), np.zeros(3), 0.0, 0])
        r[0] += A[s_].T @ A[s_]; r[1] += A[s_].T @ yn[s_]; r[2] += yn[s_] @ yn[s_]; r[3] += s_.sum()

tot = sum(r[3] for r in rows.values())
for o in (0, 1):
    print("-- after an overtaking" if o else "-- after a new runner-up", "(c_M, c_S, c_prev; s.e. of c_prev; n)")
    for e in range(1, 8):
        line = []
        n_e = 0
        for an in range(2, 9):
            r = rows.get(o * 100 + e * 10 + an)
            if r is None:
                continue
            n_e += r[3]
            th = np.linalg.pinv(r[0]) @ r[1]
            s2 = (r[2] - th @ r[1]) / (r[3] - 3)
            se = np.sqrt(s2 * np.diag(np.linalg.pinv(r[0])))
            line.append(f"a_new={an}: {th[0]:5.2f} {th[1]:5.2f} {th[2]:5.2f} (±{se[1]:.2f}, ±{se[2]:.2f}; {r[3]:,})")
        print(f"e={e} ({n_e / tot:.1%} of main case): " + " | ".join(line))
