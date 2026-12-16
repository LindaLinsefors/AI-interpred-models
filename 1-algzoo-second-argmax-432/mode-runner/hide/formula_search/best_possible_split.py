"""Best possible in the main case (S_t > 0) given only M_t, S_t and their ages, split into after a new runner-up /
after an overtaking (best_possible.py's main-case sampler).  Run: python -B best_possible_split.py > best_possible_split.txt"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import best_possible as B                                          # noqa: E402
from fs_common import natural, quantities, y_final                 # noqa: E402
from runner_given_four import L, ORD, W, w                         # noqa: E402
B.TWO = False
rng = np.random.default_rng(23)
X, t = natural(rng, 6_000_000)
q = quantities(X, t)
m = (q["case"] == 6) & (q["S"] > 0)
q = {k: v[m] for k, v in q.items()}
y = y_final(X[m], W, w, np.array(ORD), L)
G, K = 100_000, 32
qc = {k: v[:G] for k, v in q.items()}
Xr, tr = B.resample(rng, qc, 6, K)
yr = y_final(Xr, W, w, np.array(ORD), L).reshape(G, K)
v = yr.var(1, ddof=1)
qr = quantities(Xr, tr)
moved = max(np.abs(qr[k].reshape(G, K) - qc[k][:, None]).max() for k in ("M", "S", "aM", "aS"))
z = lambda a, b: (a.mean(1) - b).mean() / ((a.mean(1) - b).std() / np.sqrt(len(b)))
print(f"checks: largest change of a fixed quantity {moved:.1e}; all drawn states in the main case: {(qr['case'] == 6).all()}; "
      f"z of t {z(tr.reshape(G, K).astype(float), qc['t'].astype(float)):+.2f}, z of y {z(yr, y[:G]):+.2f}")
for name, sub, msub in (("all", np.ones(G, bool), np.ones(len(y), bool)), ("after a new runner-up", qc["aS"] < qc["aM"], q["aS"] < q["aM"]),
                        ("after an overtaking", qc["aM"] < qc["aS"], q["aM"] < q["aS"])):
    print(f"{name}: V = {v[sub].mean():.4f} (s.e. {v[sub].std() / np.sqrt(sub.sum()):.4f}); left within it {v[sub].mean() / y[msub].var():.3%}")
