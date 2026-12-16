"""Main case (S_t > 0): how constant the gate pattern of the 13 non-pulse neurons is at the event step, per kind of
event and gap e (share of states with the most common pattern, and with the two most common).  If it is nearly constant
within a (kind, e), the exact mode split of mode_split_event.py is a fixed linear map there.
Run: python -B gates_at_event.py > gates_at_event.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from runner_given_four import ORD, W, w                            # noqa: E402
X, t = natural(np.random.default_rng(41), 2_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main")
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X)
H = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H[:, c] = h
a_new = np.minimum(q["aM"], q["aS"])
he = H[np.arange(n), 9 - a_new]
code = ((he[:, ORD] > 0).astype(np.int64) << np.arange(13)).sum(1)
e = np.abs(q["aM"] - q["aS"])
print("share of states with the most common / two most common gate patterns of the 13 non-pulse neurons at the event step")
for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
    print(f"-- {kind}")
    for ee in range(1, 8):
        k = sel & (e == ee)
        _, cnt = np.unique(code[k], return_counts=True)
        cnt = np.sort(cnt)[::-1] / k.sum()
        print(f"e={ee}: {cnt[0]:.2f} / {cnt[:2].sum():.2f}  ({len(cnt)} patterns)")
