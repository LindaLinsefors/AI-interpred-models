"""How much of the runner coordinate do the four values M_{t-1}, S_{t-1}, M_t, S_t fix?

    y = zeta_runner / w_4,   zeta_runner = l_runner^T h_t[o]      (mechanistic-report/hide/modes.py)

Population: states (sequence, t) with iid inputs and t uniform on 2..9.  For a set G of quantities of a
state, V(G) = E[Var(y | G)] is measured by exact conditional resampling: G is taken from a natural
state, K fresh states are drawn from the population given G, and the unbiased variance of y within
such a group is averaged over the groups.  1 - V(G)/Var(y) is the largest R^2 a function of G can reach.

A state is stored by age: column c of X holds the input of age 9 - c (column 9 is x_t), and ages above
t hold zeros.  Zero inputs leave the zero state at zero, so the RNN's final state on X is h_t.

Run:  python -B runner_given_four.py > runner_given_four.txt        (about 4 min)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "mechanistic-report" / "hide"))
from common import ORD, W, run, w                                    # noqa: E402
from modes import LEFT                                               # noqa: E402

L = np.real(LEFT["runner"]) / w[4]              # y = h[ORD] @ L
AGE = 9 - np.arange(10)                         # age of the input in each column
TT = np.arange(2, 10)                           # the steps that have an M_{t-1} and an S_{t-1}
CASES = ["x_t below S_{t-1}", "x_t new runner-up", "x_t new maximum"]
DIST = {  # name: (draw, cdf, inverse cdf)
    "normal": (lambda rng, shape: rng.standard_normal(shape), ndtr, ndtri),
    "uniform": (lambda rng, shape: rng.uniform(-1, 1, shape), lambda c: (np.clip(c, -1, 1) + 1) / 2, lambda u: 2 * u - 1),
}
# conditioning sets.  kind: which values are fixed.  x: what happens to x_t.  t / ages: held at the state's own.
RUNGS = {
    "M_t":                           dict(kind="window", k=1),
    "M_t, S_t":                      dict(kind="window", k=2),
    "M_{t-1}, S_{t-1}":              dict(kind="prefix", x="free"),
    "four values":                   dict(kind="prefix", x="case"),
    "four values, t":                dict(kind="prefix", x="case", t=True),
    "four values, t, age of M_{t-1}": dict(kind="prefix", x="case", t=True, ages="M"),
    "four values, t, age of S_{t-1}": dict(kind="prefix", x="case", t=True, ages="S"),
    "four values, t, ages":          dict(kind="prefix", x="case", t=True, ages="both"),
    "four values, t, ages, x_t":     dict(kind="prefix", x="kept", t=True, ages="both"),
    "top 3 of x_0..x_t with ages, t": dict(kind="top", k=3),
    "top 4 of x_0..x_t with ages, t": dict(kind="top", k=4),
}


def y_final(X, chunk=1_000_000):
    """y of the RNN's final state for every row of X (B, 10)."""
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):
        h = np.zeros((len(X[i:i + chunk]), 16))
        for c in range(10):
            h = np.maximum(X[i:i + chunk, c, None] * w + h @ W.T, 0)
        out[i:i + chunk] = h[:, ORD] @ L
    return out


def describe(X, t):
    """The quantities of the states X (n, 10), t (n,) that the conditions use."""
    val = lambda A, c: np.take_along_axis(A, c, 1)
    win = np.where(AGE <= t[:, None], X, -np.inf)                    # x_0..x_t
    pre = win.copy(); pre[:, 9] = -np.inf                            # x_0..x_{t-1}
    top, ptop = np.argsort(-win, 1)[:, :4], np.argsort(-pre, 1)[:, :2]
    s = dict(X=X, t=t, x=X[:, 9], top_age=9 - top, top_val=val(win, top),
             Mp=val(pre, ptop)[:, 0], Sp=val(pre, ptop)[:, 1], aMp=9 - ptop[:, 0], aSp=9 - ptop[:, 1])
    s["M"], s["S"] = s["top_val"][:, 0], s["top_val"][:, 1]
    s["case"] = (s["x"] > s["Sp"]).astype(int) + (s["x"] > s["Mp"])  # index into CASES
    return s


def natural(rng, n, dist):
    t = rng.integers(2, 10, n)
    return describe(np.where(AGE <= t[:, None], DIST[dist][0](rng, (n, 10)), 0.0), t)


def draw_t(rng, F, K, coef, power):
    """Steps in 2..9 with P(t) proportional to coef(t) F^power(t).  F (n,) -> (n, K)."""
    c = np.cumsum(coef * F[:, None] ** power, 1)
    u = rng.random((len(F), K)) * c[:, -1:]
    return np.minimum(2 + (u[..., None] >= c[:, None, :]).sum(-1), 9)


def draw_ages(rng, lo, t, a=None):
    """Two different ages on lo..t: a uniform (unless it is given), b uniform on the others."""
    if a is None:
        a = lo + (rng.random(t.shape) * (t - lo + 1)).astype(int)
    b = lo + (rng.random(t.shape) * (t - lo)).astype(int)
    return a, b + (b >= a)


def resample(rng, s, K, kind, dist, k=2, x="case", t=False, ages=None):
    """K fresh states for every state of s, drawn from the population given the fixed quantities.

    The k largest values of a window of n iid inputs sit at uniformly random places, and the other
    inputs of the window are iid from the input distribution cut off above at the k-th value (cdf F
    there).  The window has t + 1 inputs (kind window) or t (kind prefix), so given the values
    P(t) is proportional to  (t+1) F^t,  (t+1) t F^(t-1)  and  t (t-1) F^(t-2)  for
    window k = 1, window k = 2 and prefix."""
    draw, cdf, ppf = DIST[dist]
    rep = lambda v: np.repeat(v[:, None], K, 1)
    tt = rep(s["t"])
    if kind == "window":                                             # M_t (and S_t), anywhere in x_0..x_t
        vals = [s["M"], s["S"]][:k]
        tt = draw_t(rng, cdf(vals[-1]), K, *[(TT + 1, TT), ((TT + 1) * TT, TT - 1)][k - 1])
        pins = list(zip(draw_ages(rng, 0, tt), vals))
    elif kind == "prefix":                                           # M_{t-1}, S_{t-1}, anywhere in x_0..x_{t-1}
        vals = [s["Mp"], s["Sp"]]
        if not t:
            tt = draw_t(rng, cdf(s["Sp"]), K, TT * (TT - 1), TT - 2)
        aM, aS = draw_ages(rng, 1, tt)                               # ages of M_{t-1} and S_{t-1}: free ...
        if ages == "M":                                              # ... or one or both held at the state's own
            aM, aS = draw_ages(rng, 1, tt, rep(s["aMp"]))
        elif ages == "S":
            aS, aM = draw_ages(rng, 1, tt, rep(s["aSp"]))
        elif ages == "both":
            aM, aS = rep(s["aMp"]), rep(s["aSp"])
        pins = [(aM, vals[0]), (aS, vals[1])]
    else:                                                            # the k largest of x_0..x_t at their own ages
        vals = [np.where(np.isfinite(v), v, 0.0) for v in s["top_val"][:, :k].T]   # fewer than k inputs: all fixed
        pins = [(rep(a), v) for a, v in zip(s["top_age"][:, :k].T, vals)]
    X = ppf(rng.random((len(tt), K, 10)) * cdf(vals[-1])[:, None, None])          # every input below the last fixed value
    X[AGE > tt[..., None]] = 0
    for age, v in pins:
        np.put_along_axis(X, 9 - age[..., None], rep(v)[..., None], -1)
    if kind == "prefix" and x == "free":                             # x_t is any input
        X[..., 9] = draw(rng, tt.shape)
    elif kind == "prefix":                                           # the four values fix x_t unless it is below S_{t-1}
        X[..., 9] = np.where(rep(s["case"] > 0) | (x == "kept"), rep(s["x"]), X[..., 9])
    return X, tt


def groups(rng, s, K, dist, block=25_000, **opts):
    """Mean and unbiased variance of y within each state's group of K resampled states; also the drawn steps."""
    m, v, ts = [], [], []
    for i in range(0, len(s["t"]), block):
        X, tt = resample(rng, {key: a[i:i + block] for key, a in s.items()}, K, dist=dist, **opts)
        y = y_final(X.reshape(-1, 10)).reshape(tt.shape)
        m.append(y.mean(1)); v.append(y.var(1, ddof=1)); ts.append(tt)
    return np.concatenate(m), np.concatenate(v), np.concatenate(ts)


def r2_linear(y, cols):
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum(), b


def main(dist, n_nat=4_000_000, n=200_000, K=32, seed=0):
    rng = np.random.default_rng(seed)
    nat = natural(rng, n_nat, dist); y = y_final(nat["X"]); var = y.var()
    s = {key: a[:n] for key, a in nat.items()}                       # the states whose groups are resampled
    pos = s["Sp"] > 0
    print(f"\n\n######## inputs iid {dist}; {n_nat:,} natural states, {n:,} groups of K = {K} ########")
    print(f"y over natural states: mean {y.mean():.4f}, variance {var:.4f}, sd {y.std():.4f}"
          f"   | with S_(t-1) > 0 ({(nat['Sp'] > 0).mean():.1%} of states): mean {y[nat['Sp'] > 0].mean():.4f}, variance {y[nat['Sp'] > 0].var():.4f}")

    print("\n| fixed | V = E[Var(y given fixed)] | s.e. | sqrt(V) | V / Var(y) | largest R2 | same, S_(t-1) > 0: V | V / Var | check: between + V | check: group mean - own y |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    for name, opts in RUNGS.items():
        m, v, tt = res[name] = groups(rng, s, K, dist, **opts)
        vp, d = y[nat["Sp"] > 0].var(), m - y[:n]
        print(f"| {name} | {v.mean():.4f} | {v.std() / np.sqrt(n):.4f} | {np.sqrt(v.mean()):.3f} | {v.mean() / var:.4f} | {1 - v.mean() / var:.4f} "
              f"| {v[pos].mean():.4f} | {v[pos].mean() / vp:.4f} | {m.var() - v.mean() / K + v.mean():.4f} | {d.mean():+.4f} ± {d.std() / np.sqrt(n):.4f} |")
    print(f"checks: 'between + V' = variance of the group means (minus V/K, their sampling noise) plus V; it must equal Var(y),"
          f" which is {y[:n].var():.4f} over the {n:,} states that the groups were made from."
          " 'group mean - own y' = mean over groups of (mean of the group - y of the natural state it was made from); it must be 0.")
    for name in ("M_t", "M_t, S_t", "M_{t-1}, S_{t-1}", "four values"):
        print(f"  distribution of t among resampled states, {name}: {np.round(np.bincount(res[name][2].ravel(), minlength=10)[2:] / res[name][2].size, 4)}")

    m, v, _ = res["four values"]
    print(f"\nrelative spread sd(y | four values) / |E[y | four values]| over groups with S_(t-1) > 0: "
          f"quartiles {np.round(np.quantile(np.sqrt(v[pos]) / np.abs(m[pos]), [.25, .5, .75]), 4)}; "
          f"sd(y | four values) itself, all groups: quartiles {np.round(np.quantile(np.sqrt(v), [.25, .5, .75]), 4)}, 90% {np.quantile(np.sqrt(v), .9):.4f}")

    big = nat["Sp"] > 0                                              # scale-free: y / M_t, on the states with S_(t-1) > 0
    ratio = y[big] / nat["M"][big]
    print(f"\nratio y / M_t over the natural states with S_(t-1) > 0: mean {ratio.mean():.4f}, variance {ratio.var():.4f}")
    for name in ("M_t, S_t", "four values", "four values, t", "four values, t, ages"):   # M_t is fixed in these groups
        vr = (res[name][1][pos] / s["M"][pos] ** 2).mean()
        print(f"  E[Var(y / M_t | {name})] = {vr:.4f}, which is {vr / ratio.var():.4f} of the variance of the ratio")

    print("\n| case | share of states | Var(y) in the case | V(four values) | sqrt(V) | V / Var(y in the case) | median relative spread, S_(t-1) > 0 | V(four values, t) | V(four values, t, ages) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c, name in enumerate(CASES):
        g, a = s["case"] == c, nat["case"] == c
        print(f"| {name} | {a.mean():.4f} | {y[a].var():.4f} | {v[g].mean():.4f} | {np.sqrt(v[g].mean()):.3f} | {v[g].mean() / y[a].var():.4f} "
              f"| {np.median(np.sqrt(v[g & pos]) / np.abs(m[g & pos])):.4f} | {res['four values, t'][1][g].mean():.4f} | {res['four values, t, ages'][1][g].mean():.4f} |")

    m, v, _ = res["four values, t"]
    print("\n| t | Var(y) at this t | V(four values, t) | sqrt(V) | V / Var(y at this t) | below | new runner-up | new maximum |")
    print("|---|---|---|---|---|---|---|---|")
    for t in TT:
        g, a = s["t"] == t, nat["t"] == t
        print(f"| {t} | {y[a].var():.4f} | {v[g].mean():.4f} | {np.sqrt(v[g].mean()):.3f} | {v[g].mean() / y[a].var():.4f} | "
              + " | ".join(f"{v[g & (s['case'] == c)].mean():.4f}" for c in range(3)) + " |")

    print("\nlinear fits on the natural states (no intercept, centred R2), P = positive part:")
    P = lambda a: np.maximum(a, 0)
    for label, cols in (("M_t+, S_t+", [P(nat["M"]), P(nat["S"])]),
                        ("M_(t-1)+, S_(t-1)+", [P(nat["Mp"]), P(nat["Sp"])]),
                        ("M_(t-1)+, S_(t-1)+, M_t+, S_t+", [P(nat["Mp"]), P(nat["Sp"]), P(nat["M"]), P(nat["S"])]),
                        ("M_(t-1)+, S_(t-1)+, S_t+", [P(nat["Mp"]), P(nat["Sp"]), P(nat["S"])])):
        r2, b = r2_linear(y, cols)
        print(f"  y ~ {label}: R2 = {r2:.4f}, coefficients {np.round(b, 3)}")
    return rng, b


def examples(rng, b, K=400_000):
    """Three hand-made sets of four values: the spread of y in each.  b: the fit on M_(t-1), S_(t-1), S_t."""
    print("\n\n######## examples (inputs iid normal): y among states with exactly these four values ########")
    print(f"| M_(t-1) | S_(t-1) | M_t | S_t | case | mean of y | sd of y | 5% | 95% | {b[0]:.2f} M_(t-1) + {b[1]:.2f} S_(t-1) + {b[2]:.2f} S_t | 1.9 M_t + 5.5 S_t |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for Mp, Sp, x in ((1.5, 0.5, -9.0), (1.5, 0.5, 1.0), (1.0, 0.5, 1.5)):          # x = -9: any x_t below S_(t-1)
        one = lambda v: np.array([v])
        s = dict(t=one(2), Mp=one(Mp), Sp=one(Sp), x=one(x), case=one(int(x > Sp) + int(x > Mp)))
        X, _ = resample(rng, s, K, "prefix", "normal")
        y = y_final(X[0]); M, S = max(Mp, x), sorted([Mp, Sp, x])[1]
        print(f"| {Mp} | {Sp} | {M} | {S} | {CASES[s['case'][0]]} | {y.mean():.3f} | {y.std():.3f} | {np.quantile(y, .05):.3f} | {np.quantile(y, .95):.3f} "
              f"| {b @ [Mp, Sp, S]:.2f} | {1.9 * M + 5.5 * S:.2f} |")


def selfcheck(rng):
    """The age layout gives h_t, and describe() agrees with a direct computation."""
    x = rng.standard_normal((2000, 10)); H = run(x)
    for t in TT:
        X = np.where(AGE <= t, np.roll(x, 9 - t, 1), 0.0)            # x_0..x_t moved to the right end
        s = describe(X, np.full(len(x), t)); srt = np.sort(x[:, :t + 1], 1); psrt = np.sort(x[:, :t], 1)
        assert np.abs(y_final(X) - H[:, t][:, ORD] @ L).max() < 1e-9
        assert np.array_equal(s["M"], srt[:, -1]) and np.array_equal(s["S"], srt[:, -2])
        assert np.array_equal(s["Mp"], psrt[:, -1]) and np.array_equal(s["Sp"], psrt[:, -2])
        assert np.array_equal(x[np.arange(len(x)), t - s["aMp"]], s["Mp"]) and np.array_equal(x[:, t], s["x"])
    print("self-check passed: the age layout reproduces h_t, and M, S, M_(t-1), S_(t-1), ages agree with sorting")


if __name__ == "__main__":
    selfcheck(np.random.default_rng(1))
    examples(*main("normal"))
    main("uniform", seed=5)
