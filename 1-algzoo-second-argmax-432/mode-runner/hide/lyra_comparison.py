"""Split the first row of table 7 by score, with the trained weights.

The reference derivative passes changes through all non-pulse neurons at
the event only. The unperturbed trajectory stays the same. Two checks:
recompute crossings after a small input change, and keep the total derivative
of the actual network separate from this reference.
"""
import numpy as np
from lyra_main_case_check import N, U, W, w


def sample(rng, n):
    t = rng.integers(2, 10, n)
    x = rng.standard_normal((n, 10))
    cols = np.arange(10)
    x[cols < 9 - t[:, None]] = 0
    second, first = x.argsort(1)[:, -2:].T
    event = np.maximum(first, second)
    previous = np.where(cols < event[:, None], x, -np.inf).argsort(1)[:, -2]
    r = np.arange(n)
    keep = ((t <= 8) & (event <= 7) & (event >= 2) & (x[r, second] > 0)
            & (x[r, previous] > 0))
    return (v[keep] for v in (x, second, first, previous, event))


def states(x, event, previous, eps=0):
    # h is the real state. h_changed uses the requested event derivative,
    # implemented independently by adding back the pre-activation difference.
    h = np.zeros((len(x), 16))
    h_changed = h.copy()
    actual = h.copy()
    carried = h.copy()
    for col, value in enumerate(x.T):
        at = event == col
        change = (previous == col)[:, None] * w
        z = h @ W.T + value[:, None] * w
        z_changed = h_changed @ W.T + value[:, None] * w + eps * change
        h = z.clip(min=0)
        h_changed = z_changed.clip(min=0)
        mask = np.ix_(at, N)
        h_changed[mask] = h[mask] + (z_changed[mask] - z[mask])
        on = z > 0
        actual = (actual @ W.T + change) * on
        on[mask] = True
        carried = (carried @ W.T + change) * on
    return h, h_changed, actual, carried


def crossing(h, lo, hi):
    base = h @ W.T

    def winner(x):
        return ((base + x[:, None] * w).clip(min=0) @ U.T).argmax(1)

    ok = (winner(lo) != 9) & (winner(hi) == 9)
    for _ in range(50):
        mid = (lo + hi) / 2
        wins = winner(mid) == 9
        hi, lo = np.where(wins, mid, hi), np.where(wins, lo, mid)
    z = base + hi[:, None] * w
    other = (z.clip(min=0) @ U[:9].T).argmax(1)
    return hi, ok, z > 0, other


def measure(rng, n):
    x, second, first, previous, event = sample(rng, n)
    r = np.arange(len(x))
    low = 2 * x[r, previous] - x[r, second]
    high = (x[r, first] + x[r, second]) / 2
    eps = 1e-8
    h, changed, actual, carried = states(x, event, previous, eps)
    xs, ok, on, other = crossing(h, low, high)
    xs1, ok1, on1, other1 = crossing(changed, low, high)
    # The appended input shifts the current runner-up one position left.
    keep = ok & (other == second - 1)
    slope = ((U[9] - U[other]) * on) @ w
    assert (slope[ok] > 0).all()
    denom = np.where(ok, slope, 1)

    def contributions(dh):
        response = ((dh @ W.T) * on) / denom[:, None]
        return -(response @ U[9]), (response * U[other]).sum(1)

    a, b = contributions(carried)
    aa, bb = contributions(actual)
    # Common offsets disappear from decisions. Check the split with each
    # score expressed relative to the mean of all ten scores.
    offset = (((carried @ W.T) * on) @ U.mean(0)) / denom
    centered_a, centered_b = a + offset, b - offset
    assert np.allclose(a + b, centered_a + centered_b)
    # Independently check each score at the original crossing, not only their difference.
    def scores(state):
        return (state @ W.T + xs[:, None] * w).clip(min=0) @ U.T

    ds = (scores(changed) - scores(h)) / eps
    parts_ok = (abs(-ds[:, 9] / denom - a) < 1e-4) & (abs(ds[r, other] / denom - b) < 1e-4)
    stable = ok1 & (other == other1) & (on == on1).all(1)
    agrees = parts_ok & stable & (np.abs((xs1 - xs) / eps - (a+b)) < 1e-4)
    return np.column_stack([second > first, abs(first-second), keep, agrees,
                            a, b, aa, bb, 9-event, ok, centered_a, centered_b])


def report(data):
    nru, e, keep, agrees, a, b, aa, bb, age, ok, ca, cb = data.T
    print("Eligible, retained, verified:", len(data), int(keep.sum()), int(agrees[keep > 0].sum()))
    assert agrees[keep > 0].mean() > 0.999
    for kind in [1, 0]:
        print("New runner-up" if kind else "Overtaking")
        print("a = next score, b = runner-up score, in units of boundary derivative")
        print("e, count, carried a, b, sum, mean |sum|, opposite signs, "
              "fraction cancelled, actual a, b, sum, mean |sum|, carried sum with all rivals, "
              "centered carried a, b, opposite signs, fraction cancelled")
        for gap in range(1, 7):
            k = (keep > 0) & (nru == kind) & (e == gap)
            u, v = a[k], b[k]
            total = aa[k] + bb[k]
            print(gap, k.sum(), np.round([u.mean(), v.mean(), (u+v).mean(),
                  abs(u+v).mean(), (u*v < 0).mean(), 1 - abs(u+v).sum() / (abs(u)+abs(v)).sum(),
                  aa[k].mean(), bb[k].mean(),
                  total.mean(), abs(total).mean(), (a+b)[(ok > 0) & (nru == kind) & (e == gap)].mean(),
                  ca[k].mean(), cb[k].mean(), (ca[k]*cb[k] < 0).mean(),
                  1 - abs(u+v).sum() / (abs(ca[k])+abs(cb[k])).sum()], 5))
        k = (keep > 0) & (nru == kind) & (e >= 2)
        print("e >= 2, by age since event: age, count, mean a, mean b, mean sum, mean |sum|")
        for j in np.unique(age[k]):
            sel = k & (age == j)
            u, v = a[sel], b[sel]
            print(int(j), sel.sum(), np.round([u.mean(), v.mean(), (u+v).mean(), abs(u+v).mean()], 4))


if __name__ == "__main__":
    np.set_printoptions(linewidth=210)
    batches = []
    for seed in [1612, 1613]:
        print("Seed", seed)
        rng = np.random.default_rng(seed)
        batches.append(np.concatenate([measure(rng, 100_000) for _ in range(10)]))
        report(batches[-1])
    print("Both seeds")
    report(np.concatenate(batches))
