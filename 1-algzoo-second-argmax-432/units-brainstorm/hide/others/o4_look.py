"""Runner, 2026-12-30 (angle 'Other networks'). Step 4, a look: p_n(a) of the comparators and detectors (threshold after a single 1 that is a steps old), and the
eigenvalues of the resting map, in ours and the 11 best other networks.  Output: o4_look.txt"""
import numpy as np

from nets import HERE, load

P = load(); O = dict(np.load(HERE / "o1_function.npz")); good = O["named"] >= .85; keep, acc = O["keep"][good], O["acc"][good]
top = [0] + list(keep[np.argsort(-np.where(keep > 1, acc, 0))][:11]); X = np.random.default_rng(4).standard_normal((4000, 7)); q = np.argsort(-X, 1); R = np.arange(len(X))
M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = (S > .2 * M) & (np.maximum(q[:, 0], q[:, 1]) <= 4); X, M = X[k], M[k]; out = []
polar = lambda v: "  ".join(f"{abs(z):.2f}@{np.degrees(np.angle(z)):.0f}" for z in sorted(v, key=lambda z: -abs(z)) if z.imag > -1e-9 and abs(z) > .3)
for j in top:
    w, W = P["w"][j], P["W"][j]; h = np.zeros((len(X), 16))
    for s in range(7):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    low, big = np.maximum(h @ W.T, 0) > 0, np.maximum(1.3 * M[:, None] * w + h @ W.T, 0) > 0
    comp = np.flatnonzero(((h > 0).mean(0) > .5) & (low.mean(0) > .5) & (big.mean(0) < .5)); det = np.flatnonzero((low.mean(0) < .5) & (big.mean(0) > .5)); on = np.flatnonzero(low.mean(0) > .5)
    one = np.maximum(w, 0); p = []
    for a in range(1, 10):
        p.append(-(W @ one) / w); one = np.maximum(W @ one, 0)
    p = np.array(p); out.append(f"net {j}: accuracy {P['acc'][j]:.3f}, {len(on)} neurons on by default; rates of the resting map: {polar(np.linalg.eigvals(W[np.ix_(on, on)]))}")
    if len(comp):
        out.append(f"      comparators' own block: {polar(np.linalg.eigvals(W[np.ix_(comp, comp)]))}")
    for n in list(det) + list(comp):
        out.append(f"      {'detector  ' if n in det else 'comparator'} {n:2d}: " + " ".join(f"{v:+5.2f}" for v in p[:, n]))
txt = "\n".join(out); print(txt); (HERE / "o4_look.txt").write_text(txt + "\n", encoding="utf-8")
