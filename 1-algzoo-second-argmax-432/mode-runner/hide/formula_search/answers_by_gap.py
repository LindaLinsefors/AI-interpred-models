"""Main case (S_t > 0): is the network's running answer (argmax of W_out h_t, read as an age) right, by kind of event and
gap e?  And how often is it S_prev instead?  Output: answers_by_gap.txt.  Run: python -B answers_by_gap.py"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[2] / "mechanistic-report" / "hide"))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from common import W, w, U                                         # noqa: E402
X, t = natural(np.random.default_rng(43), 4_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main")
X, q = X[m], {k: v[m] for k, v in q.items()}
h = np.zeros((len(X), 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
age = 9 - np.argmax(h @ U.T, 1)                                    # column c of X holds age 9 - c
a_new = np.minimum(q["aM"], q["aS"])
win = np.where((F.C.AGE > a_new[:, None]) & (F.C.AGE <= t[m][:, None]), X, -np.inf)
a_sv = 9 - np.argsort(-win, 1)[:, 1]
e = np.abs(q["aM"] - q["aS"])
out = ["main case, S_t > 0: share of states where the running answer is S_t (right) / S_prev / something else", ""]
for kind, sel in (("new runner-up", q["aS"] < q["aM"]), ("overtaking", q["aM"] < q["aS"])):
    out.append(f"-- {kind}")
    for ee in range(1, 8):
        k = sel & (e == ee)
        r, p = (age[k] == q["aS"][k]).mean(), (age[k] == a_sv[k]).mean()
        out.append(f"e={ee} ({k.sum():>7,}): right {r:.3f}, S_prev {p:.3f}, other {1 - r - p:.3f}")
(HERE / "answers_by_gap.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
