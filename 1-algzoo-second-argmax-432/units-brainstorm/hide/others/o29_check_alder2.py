"""Runner, 2026-12-31.  Independent check of Alder's second network (Builder/second_network.md): accuracy, tolerance; and of the table of switching points in the trained network (next input M + eps (M - S): at which eps does it start to name the old maximum),
as it is and with neuron 4 set to w4 (x - M)+ for that one step.   Output: o29_check_alder2.txt"""
import numpy as np

from nets import HERE, load
from spread_lib import run

Z = np.load("C:/Users/linda/VS Code Workspace/Builder/hide/my_weights_wide.npz"); q = tuple(np.asarray(Z[k], float).reshape(s) for k, s in (("w", 16), ("W", (16, 16)), ("U", (10, 16)))); P = load(); ours = (P["w"][0], P["W"][0], P["U"][0]); r = np.random.default_rng(3101); out = []
def acc(q, X, eps=0., draws=1, seed=0):
    g = np.random.default_rng(seed); y = np.argsort(-X, 1)[:, 1]; return np.mean([np.mean((run(*(v * (1 + eps * g.standard_normal(v.shape)) for v in q[:2]), X) @ (q[2] * (1 + eps * g.standard_normal(q[2].shape))).T).argmax(1) == y) for _ in range(draws)])
XN, XU = r.standard_normal((300_000, 10)), r.uniform(-1, 1, (300_000, 10)); s = XN[:40_000]; out.append(f"second hand-built: normal {acc(q, XN):.4f}, uniform {acc(q, XU):.4f};  every weight off by 0.1% {acc(q, s, .001, 6):.3f}, 0.3% {acc(q, s, .003, 6):.3f}, 1% {acc(q, s, .01, 6):.3f}")
def switch(q, fix, X):
    w, W, U = q; res = []; E = np.arange(-.3, .81, .05)
    for e in range(1, 8):
        tot = np.zeros(len(E)); n = 0
        for t in range(max(e, 2), 9):                                                     # t inputs read; the newcomer is input number t
            x = X[:, :t]; od = np.argsort(-x, 1); M, S = np.take_along_axis(x, od[:, :2], 1).T; k = (t - od[:, 0] == e) & (S > .2 * M); h = run(w, W, x[k]) @ W.T; M, S, m = M[k], S[k], od[k, 0]
            for i, ep in enumerate(E):
                z = M + ep * (M - S); g = np.maximum(z[:, None] * w + h, 0)
                if fix:
                    g[:, 4] = np.maximum(w[4] * (z - M), 0)
                sc = g @ U[9 - t:].T; tot[i] += np.sum(sc.argmax(1) == m)
            n += k.sum()
        p = tot / n; i = np.flatnonzero(p >= .5); res.append(np.nan if not len(i) or i[0] == 0 else E[i[0] - 1] + .05 * (.5 - p[i[0] - 1]) / (p[i[0]] - p[i[0] - 1]))
    return " ".join(f"{v:+6.2f}" for v in res)
X = r.standard_normal((60_000, 10)); out += [f"switching point by age of the maximum 1..7:   second hand-built {switch(q, False, X)}", f"                                             trained           {switch(ours, False, X)}", f"                                             trained, no sag   {switch(ours, True, X)}"]
txt = "\n".join(out); print(txt); (HERE / "o29_check_alder2.txt").write_text(txt + "\n", encoding="utf-8")
