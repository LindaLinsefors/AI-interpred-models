"""E40. The lead's own check of the resampling results (t1_resampling) used in tape_v2.md, at the last step only.
For each set V of quantities: hold V fixed, redraw everything else K times, and measure
  explained = 1 - (variance of the 7 tape coordinates / M across the redraws) / (their variance over all quiet final states),
  changed   = share of states whose answer changes when the redrawn state's tape replaces the state's own tape.
Run: python -B hide/e40_tape_resampling.py > hide/outputs/e40_tape_resampling.txt"""
from scipy.stats import norm

from tape_common import *

rng = np.random.default_rng(40)
K = 4
x = sample(60_000, 4040)
st = prefix_stats(x, 9)
x = x[st["quiet"]]
N = len(x); ar = np.arange(N)
st = prefix_stats(x, 9); pM, pS, M, S = st["pM"], st["pS"], st["M"], st["S"]
h = run(x)[:, 9]; c0 = tape_coords(h) / M[:, None]; a0 = answer(h)
tot = c0.var(0).sum()
tn = lambda hi: norm.ppf(rng.uniform(0, 1, np.shape(hi)) * norm.cdf(hi))       # N(0,1) given < hi

def contenders(y):                                     # mask of inputs with y_p > 0.75 max(runner-up before p, 0)
    out = np.zeros(y.shape, bool); top = np.full((len(y), 2), -np.inf)
    for p in range(10):
        out[:, p] = y[:, p] > 0.75 * np.maximum(top[:, 1], 0)
        top = -np.sort(-np.concatenate([top, y[:, [p]]], 1), 1)[:, :2]
    return out
def quiet_rows(y):
    o = np.argsort(-y, 1)
    return (o[:, 0] <= 7) & (o[:, 1] <= 7) & (np.sort(y, 1)[:, -2] > 0)

def ages_only():                                       # positions of maximum and runner-up kept, all values redrawn
    y = np.empty((N, 10)); todo = np.ones(N, bool)
    while todo.any():
        v = -np.sort(-rng.standard_normal((todo.sum(), 10)), 1)
        perm = np.argsort(rng.uniform(size=(todo.sum(), 8)), 1)
        rows = np.flatnonzero(todo); out = np.empty((len(rows), 10))
        free = np.array([[p for p in range(10) if p not in (pM[r], pS[r])] for r in rows])
        out[np.arange(len(rows)), pM[rows]] = v[:, 0]; out[np.arange(len(rows)), pS[rows]] = v[:, 1]
        np.put_along_axis(out, free, np.take_along_axis(v[:, 2:], perm, 1), 1)
        good = v[:, 1] > 0
        y[rows[good]] = out[good]; todo[rows[good]] = False
    return y
def values_only():                                     # the ten values kept, positions redrawn (state still quiet)
    y = np.empty((N, 10)); todo = np.ones(N, bool)
    while todo.any():
        rows = np.flatnonzero(todo)
        out = np.take_along_axis(x[rows], np.argsort(rng.uniform(size=(len(rows), 10)), 1), 1)
        good = quiet_rows(out)
        y[rows[good]] = out[good]; todo[rows[good]] = False
    return y
def top_two():                                         # values and positions of maximum and runner-up kept
    y = tn(np.broadcast_to(S[:, None], (N, 10)).copy())
    y[ar, pM], y[ar, pS] = M, S
    return y
young, old = np.maximum(pM, pS), np.minimum(pM, pS)
before = (np.arange(10)[None, :] < young[:, None]) & (np.arange(10)[None, :] != old[:, None])
xb = np.where(before, x, -np.inf); pD = xb.argmax(1); D = xb.max(1); hasD = before.any(1)
def top_two_and_displaced():                           # + the largest input that arrived before the younger of the two
    hi = np.where(before & hasD[:, None], D[:, None], S[:, None])
    y = tn(hi); y[ar, pM], y[ar, pS] = M, S
    y[hasD, pD[hasD]] = D[hasD]
    return y
srt = -np.sort(-x, 1); rank = np.argsort(np.argsort(-x, 1), 1)                 # rank 0 = largest
def top_k(k):                                          # the k largest inputs kept (value and position)
    return lambda: np.where(rank < k, x, tn(np.broadcast_to(srt[:, [k - 1]], (N, 10)).copy()))
cont = contenders(x)
def contenders_kept():
    y = x.copy(); top = np.full((N, 2), -np.inf)
    for p in range(10):
        r = ~cont[:, p]
        y[r, p] = tn(0.75 * np.maximum(top[r, 1], 0))
        top = -np.sort(-np.concatenate([top, y[:, [p]]], 1), 1)[:, :2]
    assert (contenders(y) == cont).all()
    return y
def positives_kept():
    return np.where(x > 0, x, tn(np.zeros((N, 10))))
def unrelated():
    return x[rng.permutation(N)]

print(f"{N} quiet final states; K = {K} redraws; variance of the tape coordinates / M over these states: {tot:.2f}")
print(f"contenders per state: {cont.sum(1).mean():.2f} of 10;  a displaced runner-up exists in {hasD.mean():.3f}")
print("held fixed                                         inputs kept   explained   answers changed (clipped at zero)   hybrids with a negative unit")
for name, f, kept in (("nothing (an unrelated quiet state)", unrelated, 0), ("all ten values, not their positions", values_only, np.nan),
                      ("positions of maximum and runner-up", ages_only, np.nan), ("maximum and runner-up (value and position)", top_two, 2),
                      ("the same and the displaced runner-up", top_two_and_displaced, 2 + hasD.mean()),
                      ("the three largest inputs", top_k(3), 3), ("the four largest inputs", top_k(4), 4),
                      ("the contenders", contenders_kept, cont.sum(1).mean()), ("all positive inputs", positives_kept, (x > 0).sum(1).mean())):
    cs, ch, chc, neg = [], [], [], []
    for _ in range(K):
        y = f()
        assert quiet_rows(y).all()
        hy = run(y)[:, 9]; My = y.max(1)
        cs.append(tape_coords(hy) / My[:, None])
        hyb = swap_tape(h, hy * (M / My)[:, None])
        ch.append(np.mean(answer(hyb) != a0)); chc.append(np.mean(answer(np.maximum(hyb, 0)) != a0))
        neg.append(np.mean((hyb < -0.01 * M[:, None]).any(1)))
    within = np.stack(cs).var(0, ddof=1).sum(1).mean()
    print(f"{name:48s}   {kept:6.2f}       {1 - within / tot:6.3f}      {np.mean(ch):.3f}  ({np.mean(chc):.3f})                  {np.mean(neg):.2f}")
T3 = st["T3"]
y = contenders_kept(); hy = run(y)[:, 9]; chg = answer(swap_tape(h, hy)) != a0
gap = (S - np.maximum(T3, 0)) / M
print("contender transplant, answers changed by (S - T+)/M of the state: " +
      ", ".join(f"{lo}-{hi}: {chg[(gap > lo) & (gap <= hi)].mean():.3f}" for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 9))))

# ---- cancellation between tape and rest when the non-contenders are redrawn (old entries, relative to the runner-up's entry)
old = np.arange(8)                                     # score indices of the entries of age >= 2
def rel(v):
    return (v[:, old] - v[ar, pS][:, None]) / M[:, None]
y = contenders_kept(); hy = run(y)[:, 9]
dt = rel(tape_scores(hy)) - rel(tape_scores(h))
ds = rel(hy @ U.T) - rel(h @ U.T)
dr = ds - dt
rms = lambda v: np.sqrt((v ** 2).mean())
print(f"\nnon-contenders redrawn once: change of the old entries minus the runner-up's entry, rms in units of M: "
      f"tape piece {rms(dt):.2f}, rest piece {rms(dr):.2f}, full score {rms(ds):.2f}; correlation of the two changes {np.corrcoef(dt.ravel(), dr.ravel())[0, 1]:.2f}")

# ---- the same table with the two newest inputs x_8, x_9 also kept as they are
print("\nwith the two newest inputs also kept:      explained   answers changed")
for name, f in (("maximum and runner-up (value and position)", top_two), ("the same and the displaced runner-up", top_two_and_displaced),
                ("the three largest inputs", top_k(3)), ("the four largest inputs", top_k(4)), ("the contenders", contenders_kept),
                ("all positive inputs", positives_kept)):
    cs, ch = [], []
    for _ in range(K):
        y = f(); y[:, 8:] = x[:, 8:]
        assert quiet_rows(y).all() and (y.max(1) == M).all()
        hy = run(y)[:, 9]
        cs.append(tape_coords(hy) / M[:, None]); ch.append(np.mean(answer(swap_tape(h, hy)) != a0))
    print(f"{name:44s}   {1 - np.stack(cs).var(0, ddof=1).sum(1).mean() / tot:6.3f}      {np.mean(ch):.3f}")
edges = ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 9))
for label, keep in (("all other inputs redrawn", False), ("two newest inputs kept", True)):
    chg = np.zeros(N, bool); R = 8
    rate = np.zeros(len(edges)); share = np.zeros(len(edges)); tot_c = 0
    for _ in range(R):
        y = contenders_kept()
        if keep:
            y[:, 8:] = x[:, 8:]
        chg = answer(swap_tape(h, run(y)[:, 9])) != a0
        rate += [chg[(gap > lo) & (gap <= hi)].mean() for lo, hi in edges]
        share += [chg[(gap > lo) & (gap <= hi)].sum() for lo, hi in edges]; tot_c += chg.sum()
    print(f"contender transplant, {label}: changed {tot_c / R / N:.3f};  rate by lead (S - T+)/M in bins <0.02, 0.02-0.05, 0.05-0.1, >0.1: "
          + ", ".join(f"{v / R:.3f}" for v in rate) + ";  share of the changed answers in each bin: " + ", ".join(f"{v / tot_c:.2f}" for v in share)
          + f";  share of states in each bin: " + ", ".join(f"{np.mean((gap > lo) & (gap <= hi)):.2f}" for lo, hi in edges))
