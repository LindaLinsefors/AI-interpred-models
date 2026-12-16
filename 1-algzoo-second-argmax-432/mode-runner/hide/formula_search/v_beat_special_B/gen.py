"""Natural states of cases 3, 4, 5 with all quantities and y; saved as data_<tag>_c<case>.npz.
Run: python -B gen.py <tag> <seed> <n_natural_states>   (fit: seed 777; test: seed 888)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from fs_common import natural, quantities, y_final  # noqa: E402
from runner_given_four import L, ORD, W, w  # noqa: E402

KEYS = ["M", "Mp", "Mpp", "S", "Sp", "Spp", "x0", "x1", "aM", "aS", "aMp", "aSp", "aMpp", "aSpp"]

if __name__ == "__main__":
    tag, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = {c: {k: [] for k in KEYS + ["y"]} for c in (3, 4, 5)}
    for ss in np.random.SeedSequence(seed).spawn(max(n // 1_000_000, 1)):
        X, t = natural(np.random.default_rng(ss), min(n, 1_000_000))
        y = y_final(X, W, w, np.array(ORD), L)
        q = quantities(X, t)
        for c in (3, 4, 5):
            m = q["case"] == c
            for k in KEYS:
                out[c][k].append(q[k][m].astype(np.int8 if k.startswith("a") else np.float64))
            out[c]["y"].append(y[m])
    for c in (3, 4, 5):
        np.savez(HERE / f"data_{tag}_c{c}.npz", **{k: np.concatenate(v) for k, v in out[c].items()})
        print(tag, c, len(np.concatenate(out[c]["y"])), flush=True)
