"""Runner: independent check of Alder's hand-built network (Builder/my_weights.npz): accuracy, number of nonzero weights, and the ceiling / deficit cut on it."""
import numpy as np

D = np.load("c:/Users/linda/VS Code Workspace/Builder/my_weights.npz"); w, W, U = [np.asarray(D[k], float) for k in ("w", "W", "U")]; w = w.reshape(-1); print({k: D[k].shape for k in D.files}, "nonzero", (w != 0).sum() + (W != 0).sum() + (U != 0).sum(), "largest |W|", np.abs(W).max().round(1), "|U|", np.abs(U).max().round(0))
Z = np.load("c:/Users/linda/VS Code Workspace/AI interpred models/1-algzoo-second-argmax-432/units-brainstorm/hide/others/nets.npz"); real = (Z["w"][0], Z["W"][0], Z["U"][0]); rng = np.random.default_rng(77)
for nm, X in (("normal", rng.standard_normal((400_000, 10))), ("uniform", rng.uniform(-1, 1, (400_000, 10)))):
    y = np.argsort(-X, 1)[:, 1]; res = []
    for a, b, c in ((w, W, U), real):
        h = np.zeros((len(X), 16))
        for t in range(10):
            h = np.maximum(X[:, t, None] * a + h @ b.T, 0)
        res.append((h @ c.T).argmax(1))
    print(f"{nm:8s} hand-built {np.mean(res[0] == y):.4f}   trained {np.mean(res[1] == y):.4f}   same answer {np.mean(res[0] == res[1]):.4f}   hand-built right where the trained one is wrong {np.mean((res[0] == y)[res[1] != y]):.3f}")
X = rng.standard_normal((100_000, 8)); X = X[X.max(1) > .3]; X /= X.max(1, keepdims=True); N = len(X); R = np.arange(N); od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; k = (S > .2) & (np.maximum(m, s) <= 5); C = [1, 6, 7, 8]; O = [n for n in range(16) if n not in C]
for nm, (a, b, c) in (("hand-built", (w, W, U)), ("trained", real)):
    h = np.zeros((N, 16))
    for t in range(8):
        h = np.maximum(X[:, t, None] * a + h @ b.T, 0)
    g = np.maximum(h @ b.T, 0); D2 = (c[1:9] - c[9]) / 61.8; ce, de = g[:, C] @ D2[:, C].T, -(g[:, O] @ D2[:, O].T); old = np.ones((N, 8), bool); old[R, m] = old[R, s] = False; old[:, 6:] = False; old &= k[:, None]; f = lambda v: f"{v.mean():+.2f} (sd {v.std():.2f})"
    d = (m[:, None] - np.arange(8)[None]); q = k[:, None] & (np.arange(8)[None] < 6); A = ((1 - S)[:, None] * np.cos(np.radians(42.75 if nm == "trained" else 45) * d))[q]; Y = (ce - ce[R, s][:, None] * 0)[q]; D3 = np.stack([np.ones(len(A)), A], 1); co = np.linalg.lstsq(D3, Y, rcond=None)[0]; e = Y - D3 @ co
    print(f"{nm:10s} ceiling at the maximum {f(ce[R, m][k])}, runner-up {f(ce[R, s][k])}, others {f(ce[old])};  deficit {f(de[R, m][k])}, {f(de[R, s][k])}, {f(de[old])};  r {f((ce - de)[R, m][k])}, {f((ce - de)[R, s][k])}, {f((ce - de)[old])};  wave in the ceiling: factor {co[1]:+.2f}, left {np.var(e) / np.var(Y):.3f}")
