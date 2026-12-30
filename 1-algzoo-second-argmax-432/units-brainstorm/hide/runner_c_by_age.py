"""Runner, 2026-12-30 (units brainstorm, round 3). c in  score / 61.8 = own height + c (largest of the others), by age of the maximum.
(1) at the step the maximum arrives: d(own score - mean score of the old inputs)/dx for x above every threshold = 61.8 (1 - c)
    (Juniper: -56 per unit, c = 1.9).  Natural prefixes, finite difference, and the margin itself at arrival.
(2) later: lone 1 against a new 0 (as in runner_one_formula.py), by age at the reading.
(3) two or more 1s: remembered value of a 1 by its age at the reading (age 1 = carried by neuron 5).
Output: runner_c_by_age.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us, K = U[::-1], 61.8
step = lambda h, x: np.maximum(np.asarray(x)[:, None] * w + h @ W.T, 0)
out = []
for t in (4, 6, 8):
    X = sample(40_000, seed=1420 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = step(h, X[:, s])
    top = np.sort(X, 1); M, S = top[:, -1], top[:, -2]; k = S > 0.2 * M; h, M, S = h[k], M[k], S[k]; X = X[k]
    f = lambda x: (lambda s: s[:, 0] - s[:, 1:t + 1].mean(1))(step(h, x) @ Us.T)
    x = 1.5 * M; d = (f(x + 0.01 * M) - f(x)) / (0.01 * M); on = (step(h, x)[:, [1, 6, 7, 8]] > 0).any(1)
    s1 = step(h, x) @ Us.T; own = s1[:, 0]; old = s1[np.arange(len(M)), t - X.argmax(1)]
    out.append(f"(1) {t} inputs read, new maximum x = 1.5 M: slope {np.median(d[~on]):+.1f} points per unit (all comparators off in {np.mean(~on):.2f}), so c = {1 - np.median(d[~on]) / K:.2f};  own minus old maximum's score: {np.median((own - old) / K / M):+.2f} M (c = 1.9 with lead 0.5 M alone gives {-0.9 * 0.5:+.2f} M)")
h = np.maximum(w, 0)[None]; r = []
for a in range(1, 9):
    s = step(h, np.zeros(1)) @ Us.T; r.append((s[0, a] - s[0, 0]) / K); h = step(h, np.zeros(1))
out.append("(2) lone 1, c = 1 - remembered value, by age at the reading 1..8: " + " ".join(f"{1 - v:.2f}" for v in r))
bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float); V = {a: [] for a in range(1, 9)}
for t in range(2, 9):
    m = bits[:2 ** t, :t]; m = m[m.sum(1) >= 2]; h = np.zeros((len(m), 16))
    for s in range(t):
        h = step(h, m[:, s])
    s = step(h, np.zeros(len(m))) @ Us.T; q = (s - s[:, [0]]) / K
    for p in range(t):
        V[t - p].append(q[m[:, p] > 0, t - p])
out.append("(3) two or more 1s, remembered value of a 1 by its age at the reading: " + "  ".join(f"{a}: {np.concatenate(v).mean():+.2f} (sd {np.concatenate(v).std():.2f})" for a, v in V.items()))
print("\n".join(out)); (HERE / "runner_c_by_age.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
