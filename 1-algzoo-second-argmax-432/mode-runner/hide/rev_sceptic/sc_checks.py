"""Lenses (a), (b), (d), (f): scale-free measures, linear fit by case, the direct test for M_t, earlier fits.

Run: python -B sc_checks.py > sc_checks.txt      (about 2 min)
"""
import numpy as np
from scipy.special import ndtr, ndtri

from sc_lib import L, NP_, V_of, W, describe, l, natural, states, w, y_of

rng = np.random.default_rng(23)
P = lambda a: np.maximum(a, 0)
nat = natural(rng, 4_000_000); y = y_of(nat["X"]); var = y.var()
n, K = 200_000, 16
s = {key: a[:n] for key, a in nat.items()}
m, v = V_of(rng, s, K, fix_t=False)                                   # four values fixed, t free
print(f"natural: mean {y.mean():.4f}, Var(y) {var:.4f};  V(four values) = {v.mean():.4f} +- {v.std() / np.sqrt(n):.4f}  ({100 * v.mean() / var:.2f}%)")

# ---------- (a) scale-free: y / M_t ----------
print("\n== (a) scale-free: variance of r = y / M_t at fixed four values (M_t is one of them, so Var(r | four) = Var(y | four) / M_t^2) ==")
print("| population | share | Var(r) | E[Var(r | four values)] | s.e. | left | Var(y) | V | left (y itself) |")
print("|---|---|---|---|---|---|---|---|---|")
for name, f in (("S_(t-1) > 0", lambda q: q["Sp"] > 0), ("S_(t-1) > 0.2", lambda q: q["Sp"] > 0.2), ("S_(t-1) > 0.5", lambda q: q["Sp"] > 0.5),
                ("S_(t-1) > 0, below", lambda q: (q["Sp"] > 0) & (q["case"] == 0)),
                ("S_(t-1) > 0, new runner-up", lambda q: (q["Sp"] > 0) & (q["case"] == 1)),
                ("S_(t-1) > 0, new maximum", lambda q: (q["Sp"] > 0) & (q["case"] == 2))):
    a, g = f(nat), f(s)
    r = y[a] / nat["M"][a]; e = v[g] / s["M"][g] ** 2
    print(f"| {name} | {a.mean():.3f} | {r.var():.4f} | {e.mean():.4f} | {e.std() / np.sqrt(g.sum()):.4f} | {100 * e.mean() / r.var():.1f}% "
          f"| {y[a].var():.3f} | {v[g].mean():.3f} | {100 * v[g].mean() / y[a].var():.1f}% |")
print("(every population here is a function of the four values, so the shares are proper conditional shares)")

# ---------- (d) linear fit: lack of fit by case and scale-free ----------
print("\n== (d) the three-value linear fit against the best function ==")
X3 = np.column_stack([P(nat["Mp"]), P(nat["Sp"]), P(nat["S"])])
b = np.linalg.lstsq(X3, y, rcond=None)[0]; res = y - X3 @ b
bi = np.linalg.lstsq(np.column_stack([X3, np.ones(len(y))]), y, rcond=None)[0]
resi = y - np.column_stack([X3, np.ones(len(y))]) @ bi
print(f"fit {np.round(b, 3)}: R2 {1 - (res ** 2).mean() / var:.4f};  with intercept {np.round(bi, 3)}: R2 {1 - (resi ** 2).mean() / var:.4f};  bound {1 - v.mean() / var:.4f}")
print("| population | mean squared residual of the fit | V(four values) | lack of fit = difference | its root | mean residual | lack of fit / V |")
print("|---|---|---|---|---|---|---|")
for name, f in (("all", lambda q: q["t"] > 0), ("below", lambda q: q["case"] == 0), ("new runner-up", lambda q: q["case"] == 1), ("new maximum", lambda q: q["case"] == 2),
                ("S_(t-1) <= 0", lambda q: q["Sp"] <= 0), ("S_(t-1) > 0", lambda q: q["Sp"] > 0)):
    a, g = f(nat), f(s)
    lof = (res[a] ** 2).mean() - v[g].mean()
    print(f"| {name} | {(res[a] ** 2).mean():.4f} | {v[g].mean():.4f} | {lof:.4f} | {np.sqrt(max(lof, 0)):.3f} | {res[a].mean():+.3f} | {lof / v[g].mean():.3f} |")
a, g = nat["Sp"] > 0, s["Sp"] > 0
r = y[a] / nat["M"][a]
print(f"scale-free, S_(t-1) > 0: Var(y/M_t) = {r.var():.4f}; E[(residual of the fit / M_t)^2] = {((res[a] / nat['M'][a]) ** 2).mean():.4f}; "
      f"E[Var(y/M_t | four)] = {(v[g] / s['M'][g] ** 2).mean():.4f}")
# per-case fits (free coefficients in each case)
tot = 0
for c, name in enumerate(("below", "new runner-up", "new maximum")):
    a = nat["case"] == c
    cols = X3[a][:, :2] if c == 0 else X3[a]
    bc = np.linalg.lstsq(cols, y[a], rcond=None)[0]; rc = y[a] - cols @ bc; tot += (rc ** 2).sum()
    print(f"  fit within the case {name}: coefficients {np.round(bc, 3)} (M'+, S'+" + (", S_t+" if c else "") + f"), mean squared residual {(rc ** 2).mean():.4f}")
print(f"  per-case fits together: R2 = {1 - tot / len(y) / var:.4f}")

# ---------- (f) 1: the earlier fits ----------
print("\n== (f) the earlier R2 of 0.89 and 0.88 ==")
win = np.where(9 - np.arange(10) <= nat["t"][:, None], nat["X"], -np.inf)
aMt = 9 - np.argmax(win, 1)                                           # age of M_t
X2 = np.column_stack([P(nat["M"]), P(nat["S"])])
for name, a in (("all states t = 2..9", nat["t"] > 0), ("maximum at least two steps old", aMt >= 2), ("maximum at least two steps old, S_t > 0.05", (aMt >= 2) & (nat["S"] > 0.05)),
                ("maximum 0 or 1 steps old", aMt < 2)):
    bb = np.linalg.lstsq(X2[a], y[a], rcond=None)[0]; rr = y[a] - X2[a] @ bb
    print(f"  {name} (share {a.mean():.3f}): y ~ {bb[0]:.2f} M_t+ + {bb[1]:.2f} S_t+, centred R2 {1 - (rr ** 2).mean() / y[a].var():.4f}; Var(y) there {y[a].var():.3f}")


def window_old(rng, M, S, K):
    """Fresh states given (M_t, S_t) and 'M_t is at least two steps old': P(t) ~ (t-1) t F(S)^(t-1)."""
    TT = np.arange(2, 10); F = ndtr(S)
    c = np.cumsum((TT - 1) * TT * F[:, None] ** (TT - 1), 1)
    t = np.minimum(2 + (rng.random((len(M), K))[..., None] * c[:, None, -1:] >= c[:, None, :]).sum(-1), 9)
    aM = 2 + (rng.random(t.shape) * (t - 1)).astype(int)              # 2..t
    aS = (rng.random(t.shape) * t).astype(int); aS += aS >= aM        # 0..t without aM
    X = ndtri(rng.random((len(M), K, 10)) * F[:, None, None])
    X[(9 - np.arange(10)) > t[..., None]] = 0
    np.put_along_axis(X, 9 - aM[..., None], np.repeat(M[:, None], K, 1)[..., None], -1)
    np.put_along_axis(X, 9 - aS[..., None], np.repeat(S[:, None], K, 1)[..., None], -1)
    return X, t


a = np.flatnonzero(aMt >= 2)[:150_000]
vv, mm, chk = [], [], 0.0
for i in range(0, len(a), 25_000):
    j = a[i:i + 25_000]
    X, t = window_old(rng, nat["M"][j], nat["S"][j], K)
    dd = describe(X.reshape(-1, 10), t.ravel())
    chk = max(chk, np.abs(dd["M"].reshape(t.shape) - nat["M"][j, None]).max(), np.abs(dd["S"].reshape(t.shape) - nat["S"][j, None]).max())
    yy = y_of(X.reshape(-1, 10)).reshape(t.shape); vv.append(yy.var(1, ddof=1)); mm.append(yy.mean(1))
vv, mm = np.concatenate(vv), np.concatenate(mm)
vo = y[aMt >= 2].var()
print(f"  maximum at least two steps old: V(M_t, S_t) = {vv.mean():.4f} +- {vv.std() / np.sqrt(len(vv)):.4f}, Var(y) there {vo:.4f}, "
      f"so no function of (M_t, S_t) exceeds R2 = {1 - vv.mean() / vo:.4f} there   [checks: fixed values moved by {chk:.1e}; "
      f"between + V = {mm.var() - vv.mean() / K + vv.mean():.3f} against {y[a].var():.3f}; group mean - own y: z = {(mm - y[a]).mean() / ((mm - y[a]).std() / np.sqrt(len(a))):+.2f}]")

# e02's population: all states with t >= 1
t1 = rng.integers(1, 10, 2_000_000)
X1 = np.where(9 - np.arange(10) <= t1[:, None], rng.standard_normal((len(t1), 10)), 0.0)
y1 = y_of(X1); srt = np.sort(np.where(9 - np.arange(10) <= t1[:, None], X1, -np.inf), 1)
Xc = np.column_stack([P(srt[:, -1]), P(srt[:, -2])]); bb = np.linalg.lstsq(Xc, y1, rcond=None)[0]; rr = y1 - Xc @ bb
print(f"  all states t = 1..9: y ~ {bb[0]:.2f} M_t+ + {bb[1]:.2f} S_t+, R2 as e02 computes it (1 - Var(res)/Var(y)) {1 - rr.var() / y1.var():.4f}, with the mean squared residual {1 - (rr ** 2).mean() / y1.var():.4f}")

# ---------- (b) the direct test for M_t ----------
print("\n== (b) new maxima: only x_t redrawn above M_(t-1) ==")
g = np.flatnonzero(nat["case"] == 2)[:100_000]
Kx = 16
X = np.repeat(nat["X"][g][:, None], Kx, 1)
xt = -ndtri(rng.random((len(g), Kx)) * ndtr(-nat["Mp"][g])[:, None])
X[..., 9] = xt
H = states(X.reshape(-1, 10)); yy = (H[:, NP_] @ L).reshape(len(g), Kx)
vy, vx = yy.var(1, ddof=1), xt.var(1, ddof=1)
slope = ((yy - yy.mean(1, keepdims=True)) * (xt - xt.mean(1, keepdims=True))).sum(1) / ((xt - xt.mean(1, keepdims=True)) ** 2).sum(1)
print(f"mean Var(y | everything but x_t) = {vy.mean():.5f} +- {vy.std() / np.sqrt(len(g)):.5f}; Var(x_t) = {vx.mean():.4f}; "
      f"quantiles of the per-state variance of y at 50, 90, 99, 100%: {np.round(np.quantile(vy, [.5, .9, .99, 1]), 4)}")
print(f"per-state slope dy/dx_t: mean {slope.mean():+.4f}, quartiles {np.round(np.quantile(slope, [.25, .5, .75]), 4)}, 1% and 99%: {np.round(np.quantile(slope, [.01, .99]), 3)}")
print(f"variance of y given the prefix relative to V at a new maximum ({v[s['case'] == 2].mean():.3f}): {vy.mean() / v[s['case'] == 2].mean():.4f}")
print("| old maximum's age aM | share | mean Var(y | rest) | mean slope | sd of slope |")
print("|---|---|---|---|---|")
for a_ in range(1, 10):
    q = nat["aM"][g] == a_
    print(f"| {a_} | {q.mean():.3f} | {vy[q].mean():.5f} | {slope[q].mean():+.4f} | {slope[q].std():.4f} |")
print("| t | share | mean Var(y | rest) | mean slope |")
print("|---|---|---|---|")
for t_ in range(2, 10):
    q = nat["t"][g] == t_
    print(f"| {t_} | {q.mean():.3f} | {vy[q].mean():.5f} | {slope[q].mean():+.4f} |")
# the update-rule reading: comparators off at a new maximum?
comp = [1, 6, 7, 8]
off = (H[:, comp] == 0).reshape(len(g), Kx, 4)
alloff = off.all(-1)
print(f"comparators 1, 6, 7, 8 at the step of the new maximum: off in {np.round(off.mean((0, 1)), 3)} of the redrawn states; all four off in {alloff.mean():.3f}")
qq = alloff.all(1)
print(f"states where all four are off for every redrawn x_t ({qq.mean():.3f}): mean slope {slope[qq].mean():+.4f}, sd {slope[qq].std():.4f}, mean Var(y | rest) {vy[qq].mean():.5f};  "
      f"the others: mean slope {slope[~qq].mean():+.4f}, sd {slope[~qq].std():.4f}, mean Var {vy[~qq].mean():.5f}")
lfull = np.zeros(16); lfull[NP_] = l
print(f"update-rule coefficients in units of w4 per unit of x_t: input term l.w[non-pulse]/w4 = {lfull @ w / w[4]:+.4f}; "
      f"comparator terms -l[n] w[n] / w4 for n = 1, 6, 7, 8: {np.round([-lfull[c] * w[c] / w[4] for c in comp], 3)}, sum {sum(-lfull[c] * w[c] / w[4] for c in comp):+.4f}")
wave = [0, 2, 3, 10, 11, 12, 13, 14, 15]
woff = (H[:, wave] == 0).reshape(len(g), Kx, 9)
print(f"wave neurons {wave} off at that step: {np.round(woff.mean((0, 1)), 3)};  their terms -l[n] w[n] / w4: {np.round([-lfull[c] * w[c] / w[4] for c in wave], 3)}")

# ---------- (f) 3: the write of a new runner-up by the age of the maximum ----------
print("\n== (f) case new runner-up, S_(t-1) > 0: y ~ a M + b S_(t-1) + c (x_t - S_(t-1)), by the age aM of the maximum ==")
print("| aM | states | a | b | c | R2 in the cell |")
print("|---|---|---|---|---|---|")
q0 = (nat["case"] == 1) & (nat["Sp"] > 0)
for a_ in range(1, 10):
    q = q0 & (nat["aM"] == a_)
    Xq = np.column_stack([nat["Mp"][q], nat["Sp"][q], nat["x"][q] - nat["Sp"][q]])
    bq = np.linalg.lstsq(Xq, y[q], rcond=None)[0]; rq = y[q] - Xq @ bq
    print(f"| {a_} | {q.sum()} | {bq[0]:.2f} | {bq[1]:.2f} | {bq[2]:.2f} | {1 - (rq ** 2).mean() / y[q].var():.3f} |")
print("\n== same for the case below, S_(t-1) > 0: y ~ a M + b S, by aM (rows) pooled over aS, and by the sign of aM - aS ==")
q0 = (nat["case"] == 0) & (nat["Sp"] > 0)
for name, q in [(f"aM = {a_}", q0 & (nat["aM"] == a_)) for a_ in range(1, 10)] + [("M' older than S'", q0 & (nat["aM"] > nat["aS"])), ("S' older than M'", q0 & (nat["aM"] < nat["aS"]))]:
    Xq = np.column_stack([nat["Mp"][q], nat["Sp"][q]]); bq = np.linalg.lstsq(Xq, y[q], rcond=None)[0]; rq = y[q] - Xq @ bq
    print(f"  {name}: {bq[0]:.2f} M + {bq[1]:.2f} S, R2 in the cell {1 - (rq ** 2).mean() / y[q].var():.3f}  ({q.sum()} states)")
