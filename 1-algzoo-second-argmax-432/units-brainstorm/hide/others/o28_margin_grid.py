"""Runner, 2026-12-30. Alder found the best margin (how far the maximum is held under the runner-up, in leads) to be 0.26 when all weights are slightly inexact, the same as my fit of the trained network's dip (1.26 leads), but from four values only.
Finer grid with Alder's build(A, mu); accuracy with a random relative error in every weight, mean of 4 draws, 40,000 sequences.   Guess: the optimum is broad, 0.2 to 0.35.   Output: o28_margin_grid.txt"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/linda/VS Code Workspace/Builder/hide")
from build import build                                                  # noqa: E402

from nets import HERE                                                   # noqa: E402

X = np.random.default_rng(28).standard_normal((40_000, 10)).astype(np.float32); y = np.argsort(-X, 1)[:, 1]
def acc(q, eps, seed):
    r = np.random.default_rng(seed); w, W, U = ((np.asarray(v, float) * (1 + eps * r.standard_normal(np.shape(v)))).astype(np.float32) for v in q); w = w.reshape(-1); h = np.zeros((len(X), 16), np.float32)
    for t in range(10):
        h = np.maximum(X[:, t:t + 1] * w + h @ W.T, 0)
    return np.mean((h @ U.T).argmax(1) == y)
mus = (.05, .1, .15, .2, .25, .3, .35, .4, .5, .65); out = []
with ThreadPoolExecutor(4) as ex:
    for eps, As in ((.001, (.1, .2, .3)), (.003, (.2, .3, .45)), (.01, (.3, .45, .65))):
        out.append(f"error {eps:.3f}   margin (leads): " + " ".join(f"{m:6.2f}" for m in mus))
        for A in As:
            v = list(ex.map(lambda m: np.mean([acc(build(A=A, mu=m), eps, 100 + s) for s in range(4)]), mus)); out.append(f"   spread A = {A:4.2f}            " + " ".join(f"{x:6.3f}" for x in v) + f"   best {mus[int(np.argmax(v))]:.2f}")
txt = "\n".join(out); print(txt); (HERE / "o28_margin_grid.txt").write_text(txt + "\n", encoding="utf-8")
