"""Reviewer check: after a new runner-up, is the e-dependence of the event-step coefficient of S_t (= x_te) carried by
which comparators are on?  Exact per-state input gain g = l_runner . D . w (D = non-pulse neurons on at the event step)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
FS = Path(r"c:\Users\linda\VS Code Workspace\AI interpred models\1-algzoo-second-argmax-432\mode-runner\hide\formula_search")
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent))
import fs_main as F                                         # noqa: E402
from fs_common import natural                               # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402

ORD = np.array(ORD)
COMP = [1, 6, 7, 8]
rng = np.random.default_rng(978)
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
he = H[np.arange(n), ce]
D = (he[:, ORD] > 0).astype(float)
g = (D * L[None, :]) @ w[ORD]                                 # exact gain of x_te on zeta_runner(t_e), gates held
pos = {nn: int(np.where(ORD == nn)[0][0]) for nn in COMP}
gc = sum(D[:, pos[nn]] * L[pos[nn]] * w[nn] for nn in COMP)   # the comparators' part of that gain
pat = sum((he[:, nn] > 0).astype(int) << i for i, nn in enumerate(COMP))
print("per-neuron gain l[n] w[n] of the comparators 1, 6, 7, 8:", np.round([L[pos[nn]] * w[nn] for nn in COMP], 2),
      "; all 13 on:", round(float(L @ w[ORD]), 2))
for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
    print("--", kind, ": e, mean gain g, of which comparators, rest; then the three most common comparator patterns (bits 1,6,7,8): share, mean g")
    for ee in range(1, 8):
        k = sel & (e == ee)
        ps, cnt = np.unique(pat[k], return_counts=True)
        top = np.argsort(-cnt)[:3]
        s = " | ".join(f"{''.join(str(ps[i] >> b & 1) for b in range(4))}: {cnt[i] / k.sum():.2f}, g {g[k][pat[k] == ps[i]].mean():6.2f}" for i in top)
        print(f"e={ee}: g {g[k].mean():6.2f} = comp {gc[k].mean():6.2f} + rest {(g - gc)[k].mean():6.2f} (sd of g {g[k].std():.2f}) || {s}")
