"""Small local test of the search: 400k states, one case, exact 2, small beam; compares with a brute-force
lstsq on the selected subsets.   Run:  python -B smoke_local.py [case]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fs_common import CASES, design, natural, quantities, y_final   # noqa: E402
from fs_search import search                                        # noqa: E402

if __name__ == "__main__":
    from runner_given_four import L, ORD, W, w
    case = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    spec = json.loads((HERE / "spec.json").read_text())[str(case)]
    X, t = natural(np.random.default_rng(1), 400_000)
    q = quantities(X, t)
    y = y_final(X, W, w, ORD, L)
    m = q["case"] == case
    qc = {k: v[m] for k, v in q.items()}
    A, gid = design(qc, spec)
    yc = y[m]
    G, b, yy = A.T @ A, A.T @ yc, yc @ yc
    var_n = ((yc - yc.mean()) ** 2).sum()
    s, res = search(G, b, yy, gid, exact=2, beam=300, kmax=6, top=3, var_n=var_n, procs=4)
    for k, lst in res.items():
        r, sub = lst[0]
        cols = s.colsof(list(sub))
        beta = np.linalg.lstsq(A[:, cols], yc, rcond=None)[0]
        brute = ((yc - A[:, cols] @ beta) ** 2).sum()
        print(f"k={k}: rss {r / var_n:.4%} of the case's variance; brute force {brute / var_n:.4%};  "
              + "; ".join(f"{spec[g]['value']}{'+' if spec[g]['sign'] > 0 else '-'} * {spec[g]['label']}" for g in sub))
