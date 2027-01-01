"""Runner, 2026-12-31.  Alder and I get different tolerances for the second hand-built network (82 / 70.5% against 87 / 78% at 0.1 / 0.3% errors, 6 draws each).  Chance?  40 draws of the errors, 20,000 sequences: mean, spread over the draws.   Output: o31_tolerance2.txt"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from nets import HERE, load

F = np.float32; get = lambda f: tuple(np.asarray(np.load(f)[k], F).reshape(s) for k, s in (("w", 16), ("W", (16, 16)), ("U", (10, 16)))); P = load(); N = {"first hand-built": get("C:/Users/linda/VS Code Workspace/Builder/my_weights.npz"), "second hand-built": get("C:/Users/linda/VS Code Workspace/Builder/hide/my_weights_wide.npz"), "trained": tuple(P[k][0].astype(F) for k in ("w", "W", "U"))}
X = np.random.default_rng(3103).standard_normal((20_000, 10)).astype(F); y = np.argsort(-X, 1)[:, 1]
def one(a):
    q, eps, s = a; g = np.random.default_rng(s); w, W, U = (v * (1 + eps * g.standard_normal(v.shape)).astype(F) for v in q); h = np.zeros((len(X), 16), F)
    for t in range(10):
        h = np.maximum(X[:, t:t + 1] * w + h @ W.T, 0)
    return np.mean((h @ U.T).argmax(1) == y)
out = [f"{'':18s} {'error':>6s} {'mean':>6s} {'sd over draws':>13s} {'10%':>6s} {'90%':>6s}   mean of 6 draws ranges over (10 to 90%)"]
with ThreadPoolExecutor(6) as ex:
    for nm, q in N.items():
        for eps in (.001, .003, .01):
            v = np.array(list(ex.map(one, [(q, eps, 500 + s) for s in range(40)]))); m6 = [np.random.default_rng(i).choice(v, 6).mean() for i in range(2000)]; out.append(f"{nm:18s} {eps:6.3f} {v.mean():6.3f} {v.std():13.3f} {np.quantile(v, .1):6.3f} {np.quantile(v, .9):6.3f}   {np.quantile(m6, .1):.3f} to {np.quantile(m6, .9):.3f}")
txt = "\n".join(out); print(txt); (HERE / "o31_tolerance2.txt").write_text(txt + "\n", encoding="utf-8")
