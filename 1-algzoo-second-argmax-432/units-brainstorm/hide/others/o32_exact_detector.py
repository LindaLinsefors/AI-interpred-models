"""Runner, 2026-12-31.  Since 11-19: with an exact detector of new maxima, neuron 4 = w4 (x - M)+ at every step, accuracy falls from 95.3 to 93.1%, unexplained.  Alder's sag gives a reason: the real neuron 4 holds w4 (x - top)+ with the top below M, and the extra push covers a late release.
Test: use the exact value only at some steps.  Predictions if that is the reason: most of the loss comes from true new maxima that beat the old one by less than half a lead, with the old one at least 3 steps old, and the new mistakes name the newcomer instead of the old maximum.
Rival: the loss comes from what the smaller pulse leaves behind later (the new maximum's value and clock too small), at any margin.   Output: o32_exact_detector.txt"""
import numpy as np

from nets import HERE, load

P = load(); w, W, U = (P[k][0] for k in ("w", "W", "U")); N = 400_000; X = np.random.default_rng(3201).standard_normal((N, 10)); od = np.argsort(-X, 1); y = od[:, 1]; R = np.arange(N)
def run(rule, last=False):
    h = np.zeros((N, 16)); M = np.full(N, -np.inf); S = M.copy(); am = np.zeros(N)
    for t in range(10):
        x = X[:, t]; g = np.maximum(x[:, None] * w + h @ W.T, 0); Mp = np.maximum(M, 0); lead = np.maximum(Mp - np.maximum(S, 0), 1e-9); u = (x - Mp) / lead; k = rule(x, Mp, u, am) if t and (t == 9 or not last) else np.zeros(N, bool); g[k, 4] = np.maximum(w[4] * (x - Mp), 0)[k]; h = g
        new = x > M; S = np.where(new, M, np.maximum(S, x)); M = np.where(new, x, M); am = np.where(new, 1, am + 1)
    return (h @ U.T).argmax(1)
a0 = run(lambda *a: np.zeros(N, bool)); b0 = np.mean(a0 != y); out = [f"accuracy {1 - b0:.4f}", f"{'neuron 4 exact at':62s} {'accuracy':>8s} {'change':>8s}"]; rules = (("every step", lambda x, M, u, a: np.ones(N, bool)), ("inputs below the maximum only (no false alarms)", lambda x, M, u, a: x <= M), ("new maxima only", lambda x, M, u, a: x > M),
    ("  new maxima, old one at least 3 steps old", lambda x, M, u, a: (x > M) & (a >= 3)), ("  new maxima, old one 1 or 2 steps old", lambda x, M, u, a: (x > M) & (a < 3)), ("  new maxima by less than 0.5 leads, old one >= 3 steps old", lambda x, M, u, a: (x > M) & (a >= 3) & (u < .5)), ("  new maxima by 0.5 leads or more, old one >= 3 steps old", lambda x, M, u, a: (x > M) & (a >= 3) & (u >= .5)))
for nm, r in rules:
    for last in (False, True):
        a = run(r, last); out.append(f"{nm + (', last step only' if last else ''):62s} {np.mean(a == y):8.4f} {100 * (np.mean(a == y) - 1 + b0):+8.2f}")
        if nm == "every step":
            k = (a != y) & (a0 == y); rk = np.argsort(od, 1)[R, a]; out.append(f"    its {k.sum():,} new mistakes name: the maximum {np.mean(rk[k] == 0):.2f}, the third {np.mean(rk[k] == 2):.2f}, others {np.mean(rk[k] > 2):.2f}")
txt = "\n".join(out); print(txt); (HERE / "o32_exact_detector.txt").write_text(txt + "\n", encoding="utf-8")
