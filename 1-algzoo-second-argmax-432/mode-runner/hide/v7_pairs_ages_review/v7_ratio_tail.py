"""Why the ratio column y / M_t is heavy-tailed.

1. y does not go to 0 with M_t when the other inputs are negative, so y / M_t grows like 1 / M_t.
2. The groups that carry the numerator of the ratio column for (M_{t-1}, S_t) with ages.

Run:  python -B v7_ratio_tail.py > v7_ratio_tail.txt
"""
import sys

import numpy as np

sys.dont_write_bytecode = True
import v7_lib as L                                                    # noqa: E402

sys.path.insert(0, str(L.HERE.parent))
import runner_pairs_ages as lead                                      # noqa: E402

rng = np.random.default_rng(5)
print("1. states at t = 4 with x = (-1, eps, -0.5, eps / 2, -0.8): y, and y / M_t")
for eps in (1.0, 0.1, 0.01, 0.001):
    X = np.zeros((1, 10)); X[0, 5:] = [-1, eps, -0.5, eps / 2, -0.8]
    y = L.y_age(X)[0]
    print(f"   eps = {eps}: y = {y:.4f}, y / M_t = {y / eps:.2f}")
X, t = L.natural(rng, 4_000_000, "normal"); nat = L.desc(X, t); nat["y"] = L.y_age(X)
g = nat["S"] > 0
print("   natural states with S_t > 0, by M_t: mean of y^2 and of (y / M_t)^2")
for lo, hi in ((0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, 9)):
    b = g & (nat["M"] >= lo) & (nat["M"] < hi)
    print(f"   {lo} <= M_t < {hi}: {b.sum():,} states, E[y^2] = {(nat['y'][b] ** 2).mean():.3f}, E[(y / M_t)^2] = {((nat['y'][b] / nat['M'][b]) ** 2).mean():.1f}")

print("\n2. (M_{t-1}, S_t) with ages, steps free: within-group variance of y / M_t, 100,000 groups of K = 16, by case of the group and by S_t")
n, K = 100_000, 16
s = {k: a[:n] for k, a in nat.items()}
vr = []
for i in range(0, n, 25_000):
    sb = {k: a[i:i + 25_000] for k, a in s.items()}
    Xf, tf = lead.resample(rng, sb, K, "M_{t-1}, S_t", "normal", False)
    d = L.desc(Xf.reshape(-1, 10), tf.ravel()); y = L.y_age(Xf.reshape(-1, 10))
    vr.append((y / d["M"]).reshape(tf.shape).var(1, ddof=1))
vr = np.concatenate(vr); pos = s["S"] > 0
print(f"   mean over groups with S_t > 0: {vr[pos].mean():.4f} ± {vr[pos].std() / np.sqrt(pos.sum()):.4f}")
for c, name in enumerate(("below", "new runner-up", "new maximum")):
    for lo, hi in ((0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 9)):
        b = pos & (s["case"] == c) & (s["S"] >= lo) & (s["S"] < hi)
        print(f"   {name}, {lo} <= S_t < {hi}: {b.sum():,} groups ({b.sum() / pos.sum():.4f}), mean variance {vr[b].mean():.3f}, share of the numerator {vr[b].sum() / vr[pos].sum():.3f}")
top = np.argsort(-np.where(pos, vr, 0))[:5]
print("   five largest groups: " + "; ".join(f"variance {vr[i]:.0f}, S_t = {s['S'][i]:.4f}, M_(t-1) = {s['Mp'][i]:.4f}, case {s['case'][i]}" for i in top))
