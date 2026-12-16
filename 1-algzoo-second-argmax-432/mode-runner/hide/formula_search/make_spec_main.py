"""Candidate sets of the main-case variants (fs_main.py) on pilot rows (seed 100); saved as spec_main.json.
Run:  python -B make_spec_main.py > make_spec_main.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_main as F                                               # noqa: E402
from fs_common import natural                                     # noqa: E402

if __name__ == "__main__":
    X, t = natural(np.random.default_rng(100), 600_000)
    q = F.quantities(X, t)
    specs = {}
    for v in F.VARIANTS:
        m = F.mask(q, v)
        qc = {k: a[m][:40_000] for k, a in q.items()}
        specs[v] = F.build_spec(qc, v)
        ncol = sum(len(g["cols"]) for g in specs[v])
        print(f"{v}: {m.mean():.4f} of states; {len(specs[v])} groups, {ncol} columns", flush=True)
    (HERE / "spec_main.json").write_text(json.dumps(specs))
