"""Fresh states of cases (0,1), (0,>1), (1,0): fit set (seed 41, 20M natural states) and test set (seed 43, 48M).
Saves raw rows per case: values [M, Mp, Mpp, S, Sp, Spp, x0, x1], ages [aM, aS, aMp, aSp, aMpp, aSpp], t, y.
Run: python -B gen.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from fs_common import AGE, natural, quantities, y_final  # noqa: E402

VALS = ["M", "Mp", "Mpp", "S", "Sp", "Spp", "x0", "x1"]
AGES = ["aM", "aS", "aMp", "aSp", "aMpp", "aSpp"]
CASES = (0, 1, 2)
CHUNK = 2_000_000


def weights():
    from runner_given_four import L, ORD, W, w
    return W, w, np.array(ORD), L


def chunk(ss):
    W, w, ORD, L = weights()
    X, t = natural(np.random.default_rng(ss), CHUNK)
    win = np.where(AGE <= t[:, None], X, -np.inf)
    idx = np.argsort(-win, 1)[:, :2]
    aM, aS = np.minimum(9 - idx[:, 0], 2), np.minimum(9 - idx[:, 1], 2)
    keep = ((aM == 0) & (aS == 1)) | ((aM == 0) & (aS == 2)) | ((aM == 1) & (aS == 0))
    X, t = X[keep], t[keep]
    q = quantities(X, t)
    y = y_final(X, W, w, ORD, L)
    out = {}
    for c in CASES:
        m = q["case"] == c
        out[c] = (np.column_stack([q[v][m] for v in VALS]), np.column_stack([q[a][m] for a in AGES]).astype(np.int8),
                  t[m].astype(np.int8), y[m])
    return out


def run(seed, n_states, tag):
    sss = np.random.SeedSequence(seed).spawn(n_states // CHUNK)
    with Pool(16) as pool:
        parts = pool.map(chunk, sss)
    for c in CASES:
        V = np.concatenate([p[c][0] for p in parts]); A = np.concatenate([p[c][1] for p in parts])
        T = np.concatenate([p[c][2] for p in parts]); Y = np.concatenate([p[c][3] for p in parts])
        np.savez(HERE / f"data_{tag}_c{c}.npz", V=V, A=A, t=T, y=Y)
        print(tag, c, len(Y), flush=True)


if __name__ == "__main__":
    run(41, 20_000_000, "fit")
    run(43, 48_000_000, "test")
