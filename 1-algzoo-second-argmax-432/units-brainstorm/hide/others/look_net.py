"""Runner, 2026-12-30. One network, neuron by neuron.  python -B look_net.py <index> [...]
Each neuron is rescaled (this changes nothing in the network): with a real input weight to |w| = 1, otherwise to rms activity 1.
share = part of the variance of its pre-activation that comes from the newest input;  on = share of quiet steps (low next input) in which it is on;
for input-reading neurons (share > 0.05): p(a), a = 1..9 = threshold after a single 1;  law = rms error of threshold = S + p(a) (M - S) in units of M;
for the others: the regression of the pre-activation one step on, on what is known ... only its weights on the input-reading ones are printed (W rows, rescaled)."""
import sys

import numpy as np

from nets import load

P = load(); rng = np.random.default_rng(8); X = rng.standard_normal((6000, 7)); q = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = (S > .2 * M); np.set_printoptions(linewidth=230, suppress=True)
for j in map(int, sys.argv[1:]):
    w, W, U = P["w"][j].copy(), P["W"][j].copy(), P["U"][j].copy(); h = np.zeros((len(X), 16)); hs = []
    for s in range(7):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0); hs.append(h)
    back = np.concatenate(hs[2:-1]) @ W.T; share = w ** 2 / (w ** 2 + back.var(0)); rms = np.sqrt((np.concatenate(hs[2:]) ** 2).mean(0)); c = np.where(share > .05, abs(w), rms)
    w, W, U = w / c, W / c[:, None] * c[None], U * c; low = (h[k] / c) @ W.T; on = (low > 0).mean(0); one = np.maximum(w, 0); p = []
    for a in range(9):
        p.append(W @ one); one = np.maximum(W @ one, 0)
    p = np.array(p).T; a = 6 - q[k, 0] + 1; th = -low / np.where(share > .05, w, 1); order = np.lexsort((np.round(on), -np.round(share, 1)))
    print(f"\nnet {j}, accuracy {P['acc'][j]:.3f}\n  n  share   w    on   " + "p(a) of the readers, a = 1..9 | law error")
    for n in order:
        rd = share[n] > .05; pr = -p[n] / w[n] if rd else p[n]
        law = np.sqrt(np.mean(((th[:, n] - S[k] - pr[np.minimum(a, 9) - 1] * (M[k] - S[k])) / M[k]) ** 2)) if rd else np.nan
        print(f" {n:2d}  {share[n]:.2f}  {w[n]:+.2f}  {on[n]:.2f}   " + (" ".join(f"{v:+5.2f}" for v in pr) + (f" | {law:.2f}" if rd else "   (pre-activation after a single 1)")))
    o = list(order); print("W (rows = reader, columns = source), in the order above:\n      " + " ".join(f"{n:5d}" for n in o))
    for n in o:
        print(f"  {n:2d}  " + " ".join(f"{v:+5.1f}" if abs(v) >= .05 else "   . " for v in W[n, o]))
    print("U (rows: age 0..9):")
    for age in range(10):
        v = U[9 - age, o] - U[:, o].mean(0); print(f"  {age:2d}  " + " ".join(f"{x:+5.1f}" if abs(x) >= .05 else "   . " for x in v))
