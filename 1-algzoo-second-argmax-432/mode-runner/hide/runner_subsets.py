"""Which of M_{t-1}, S_{t-1}, M_t, S_t does the runner coordinate need?

For every subset q of the four values: V(q) = E[Var(y | q)], y = zeta_runner / w_4, by exact conditional
resampling (population, age layout and method as in runner_given_four.py).

Write M', S' for M_{t-1}, S_{t-1}, x for x_t, and F for the cdf of one input.  The case of a state is
"below" (x < S'), "new runner-up" (S' < x < M', then S_t = x) or "new maximum" (x > M', then M_t = x, S_t = M').
Given q, a fresh state is made of one of two pieces (which one can depend on the case, when q reveals it):

  prefix piece   M' (and S') at uniform places of x_0..x_{t-1}, the other prefix inputs iid below the smaller
                 of the two, and x given separately.    P(t) ~ t (t-1) F(S')^(t-2),  or  t F(M')^(t-1) without S'
  window piece   M_t at a uniform place of x_0..x_t (of the prefix, if q says that it is there), S_t at a uniform
                 other place of x_0..x_t, the other inputs iid below the smaller of the two.
                 P(t) ~ (places for M_t) (places for S_t) F(S_t)^(t-1),  or  (t+1) F(M_t)^t without S_t

A value that q leaves free is drawn from the input distribution, cut to the range that the case allows.
Where q is compatible with two cases, the case is drawn with its conditional probability (see resample).

Run:  python -B runner_subsets.py normal > runner_subsets_normal.txt      (about 5 min; likewise "uniform")
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_given_four import AGE, DIST, TT, describe, draw_ages, draw_t, natural, r2_linear, y_final   # noqa: E402

NAME = {"Mp": "M_{t-1}", "Sp": "S_{t-1}", "M": "M_t", "S": "S_t"}
CHECKED = ("y", "Mp", "Sp", "M", "S", "x", "t", "aMp", "aSp", "case0", "case1", "case2")   # compared with the natural states


def resample(rng, s, K, fixed, dist):
    """K fresh states (n, K, 10) for every state of s, drawn from the population given the values in `fixed`; and their steps."""
    draw, cdf, ppf = DIST[dist]
    n = len(s["t"])
    rep = lambda v: np.repeat(v[:, None], K, 1)
    u = lambda: rng.random((n, K))
    below = lambda c: ppf(u() * cdf(c))                              # an input below c
    above = lambda c: -below(-c)                                     # an input above c (both distributions are symmetric)
    between = lambda a, b: ppf(cdf(a) + u() * (cdf(b) - cdf(a)))
    Mp, Sp, M, S, x, case = (rep(s[key]) for key in ("Mp", "Sp", "M", "S", "x", "case"))

    def fill(t, cut, pins):
        X = ppf(rng.random((n, K, 10)) * cdf(cut)[:, None, None])    # every input iid below the cut ...
        X[AGE > t[..., None]] = 0                                    # ... nothing before x_0 ...
        for age, v in pins:                                          # ... and the given values at their ages
            np.put_along_axis(X, 9 - age[..., None], v[..., None], -1)
        return X, t

    def prefix(Mp_, x_, two=True):
        """M_{t-1} = Mp_ and (if two) S_{t-1} at uniform places of the prefix; x_t = x_.
        The other inputs are cut at the state's own S_{t-1} (two) or M_{t-1}: with two=False pass Mp_ = Mp only."""
        cut = s["Sp"] if two else s["Mp"]
        t = draw_t(rng, cdf(cut), K, TT * (TT - 1) if two else TT, TT - 2 if two else TT - 1)
        aM, aS = draw_ages(rng, 1, t)
        return fill(t, cut, [(aM, Mp_)] + [(aS, Sp)] * two + [(np.zeros_like(t), x_)])

    def window(M_, two=True, lo=0):
        """M_t = M_ at a uniform age in lo..t and (if two) S_t at a uniform other age in 0..t.
        The other inputs are cut at the state's own S_t (two) or M_t: with two=False pass M_ = M and lo = 0 only."""
        cut = s["S"] if two else s["M"]
        t = draw_t(rng, cdf(cut), K, (TT + 1 - lo) * (TT if two else 1), TT - 1 if two else TT)
        aM = draw_ages(rng, lo, t)[0]
        return fill(t, cut, [(aM, M_)] + [(draw_ages(rng, 0, t, aM)[1], S)] * two)

    pick = lambda mask, a, b: (np.where(mask[..., None], a[0], b[0]), np.where(mask, a[1], b[1]))
    f, coin, free = frozenset(fixed), u() < 0.5, draw(rng, (n, K))
    low, new_max = case == 0, case == 2                              # x_t below S_{t-1};  x_t above M_{t-1}
    if f == {"Mp", "Sp", "M", "S"}:                                  # x_t is fixed unless it is below S_{t-1}
        return prefix(Mp, np.where(low, below(Sp), x))
    if f == {"Mp", "Sp", "S"}:                                       # without M_t: a new maximum can be any value above M_{t-1}
        return prefix(Mp, np.where(low, below(Sp), np.where(new_max, above(Mp), x)))
    if f == {"Mp", "Sp", "M"}:                                       # without S_t: if M_t = M_{t-1}, x_t is anything below it
        return prefix(Mp, np.where(new_max, x, below(Mp)))
    if f == {"Sp", "M", "S"}:                                        # without M_{t-1}: if S_t > S_{t-1}, x_t is M_t or S_t, 1 : 1
        return prefix(np.where(low | coin, M, S), np.where(low, below(Sp), np.where(coin, S, M)))
    if f == {"Mp", "M", "S"}:                                        # without S_{t-1}: it is anything below M_{t-1} (new maximum),
        return pick(new_max, prefix(Mp, x, two=False), window(M, lo=1))   # or S_t sits anywhere but where M_t = M_{t-1} is
    if f == {"Mp", "Sp"}:
        return prefix(Mp, free)
    if f == {"M", "S"}:
        return window(M)
    if f == {"Mp", "M"}:
        return prefix(Mp, np.where(new_max, x, below(Mp)), two=False)
    if f == {"Mp", "S"}:                                             # S_t = M_{t-1}: new maximum of any size; else M_t = M_{t-1}
        return pick(new_max, prefix(Mp, above(Mp), two=False), window(M, lo=1))
    if f == {"Sp", "M"}:                                             # M_t was there (x_t below it) or x_t = M_t; odds F(M_t) : F(M_t) - F(S_{t-1})
        old = u() * (2 * cdf(M) - cdf(Sp)) < cdf(M)
        return prefix(np.where(old, M, between(Sp, M)), np.where(old, below(M), M))
    if f == {"Sp", "S"}:                                             # S_t > S_{t-1}: x_t = S_t under a larger M_{t-1}, or M_{t-1} = S_t under a larger x_t, 1 : 1
        return prefix(np.where(low, above(Sp), np.where(coin, above(S), S)),
                      np.where(low, below(Sp), np.where(coin, S, above(S))))
    if f == {"M"}:
        return window(M, two=False)
    if f == {"S"}:
        return window(above(S))
    if f == {"Mp"}:
        return prefix(Mp, free, two=False)
    if f == {"Sp"}:
        return prefix(above(Sp), free)
    raise ValueError(fixed)


def groups(rng, s, K, fixed, dist, block=25_000, K_check=8):
    """Per state of s: mean and unbiased variance of y in its group of K fresh states.  Also two checks on the
    first K_check fresh states of each group: the largest change of a fixed value (must be 0), and for every
    other quantity the group mean minus the state's own value (must average to 0 over the groups)."""
    m, v, moved, diff = [], [], 0.0, {key: [] for key in CHECKED}
    for i in range(0, len(s["t"]), block):
        sb = {key: a[i:i + block] for key, a in s.items()}
        X, t = resample(rng, sb, K, fixed, dist)
        y = y_final(X.reshape(-1, 10)).reshape(t.shape)
        m.append(y.mean(1)); v.append(y.var(1, ddof=1))
        d = describe(X[:, :K_check].reshape(-1, 10), t[:, :K_check].ravel())
        d["y"] = y[:, :K_check].ravel()
        for c in range(3):
            d[f"case{c}"], sb[f"case{c}"] = (d["case"] == c).astype(float), (sb["case"] == c).astype(float)
        for key in CHECKED:
            g = d[key].reshape(-1, K_check)
            if key in fixed:
                moved = max(moved, np.abs(g - sb[key][:, None]).max())
            else:
                diff[key].append(g.mean(1) - (sb[key] if key != "y" else y_final(sb["X"])))
    diff = {key: np.concatenate(a) for key, a in diff.items() if a}
    z = {key: a.mean() / (a.std() / np.sqrt(len(a))) for key, a in diff.items() if a.std() > 0}   # std 0: the fixed values determine it
    return np.concatenate(m), np.concatenate(v), moved, z


def main(dist, n_nat=4_000_000, n=200_000, K=32, seed=0):
    rng = np.random.default_rng(seed)
    nat = natural(rng, n_nat, dist); y = y_final(nat["X"]); var = y.var()
    s = {key: a[:n] for key, a in nat.items()}
    print(f"\n\n######## inputs iid {dist}; {n_nat:,} natural states, {n:,} groups of K = {K} ########")
    print(f"y over natural states: mean {y.mean():.4f}, variance {var:.4f}; over the {n:,} states of the groups: variance {y[:n].var():.4f}")
    print("\n| fixed | V = E[Var(y given fixed)] | s.e. | sqrt(V) | V / Var(y) | largest R2 | R2 of the best linear combination | check: between + V | check: largest change of a fixed value | check: largest abs z | which |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    v, allz = {}, []                                                 # v[fixed]: the variance within each group
    for k in (4, 3, 2, 1):
        for fixed in combinations(NAME, k):
            m, v[fixed], moved, z = groups(rng, s, K, fixed, dist)
            V, (lin, coef) = v[fixed].mean(), r2_linear(y, [np.maximum(nat[key], 0) for key in fixed])   # no intercept, positive parts
            worst = max(z, key=lambda key: abs(z[key])); allz += list(z.values())
            print(f"| {', '.join(NAME[key] for key in fixed)} | {V:.4f} | {v[fixed].std() / np.sqrt(n):.4f} | {np.sqrt(V):.3f} | {V / var:.4f} | {1 - V / var:.4f} | {lin:.4f} {np.round(coef, 3)} "
                  f"| {m.var() - V / K + V:.4f} | {moved:.1e} | {abs(z[worst]):.2f} | {worst} |")
    allz = np.abs(allz)
    print(f"checks: z = (mean over groups of [group mean of a quantity - the same quantity of the natural state the group was made from]) / its s.e.,"
          f" for the quantities {CHECKED} that are not fixed; {len(allz)} values of z in all, of which {np.sum(allz > 2)} above 2 and {np.sum(allz > 3)} above 3"
          f" (expected for exact sampling: about {0.0455 * len(allz):.0f} and {0.0027 * len(allz):.1f})."
          " The linear combination is of the positive parts of the fixed values, without intercept, fitted on all natural states (centred R2, coefficients in brackets).")

    four, by_case = v[tuple(NAME)], lambda a: " | ".join(f"{a[s['case'] == c].mean():.3f}" for c in range(3))
    print("\n| removed from the four | V without it | V / Var(y) | rise of V over all four | rise / Var(y) | V without it where x_t is below S_{t-1} | where x_t is a new runner-up | where x_t is a new maximum |")
    print("|---|---|---|---|---|---|---|---|")
    for key in NAME:
        a = v[tuple(k for k in NAME if k != key)]
        print(f"| {NAME[key]} | {a.mean():.4f} | {a.mean() / var:.4f} | {(a - four).mean():+.4f} ± {(a - four).std() / np.sqrt(n):.4f} | {(a - four).mean() / var:+.4f} | {by_case(a)} |")
    print(f"| (nothing: all four fixed) | {four.mean():.4f} | {four.mean() / var:.4f} | | | {by_case(four)} |")
    print("(s.e. of a rise: from the differences group by group; the case is that of the natural state the group was made from)")

    # the size of a new maximum: redraw only x_t (above M_{t-1}), keep every other input
    rng, g = np.random.default_rng(seed + 1000), s["case"] == 2
    X = np.repeat(s["X"][g][:, None], K, 1)
    X[..., 9] = -DIST[dist][2](rng.random(X.shape[:2]) * DIST[dist][1](-s["Mp"][g])[:, None])
    yv, xv = y_final(X.reshape(-1, 10)).reshape(X.shape[:2]).var(1, ddof=1).mean(), X[..., 9].var(1, ddof=1).mean()
    print(f"\nnew maxima ({g.mean():.4f} of the states): with only x_t redrawn above M_(t-1) and every other input kept, y has variance {yv:.5f} "
          f"on average (x_t itself: {xv:.4f}).  Leaving M_t out of the four can therefore raise V by at most {g.mean():.4f} x {yv:.5f} = {g.mean() * yv:.5f}.")


if __name__ == "__main__":                                           # python -B runner_subsets.py [normal|uniform] [n]
    small = dict(n_nat=400_000, n=int(sys.argv[2]), K=8) if len(sys.argv) > 2 else {}
    for dist, seed in (("normal", 0), ("uniform", 5)):
        if len(sys.argv) == 1 or sys.argv[1] == dist:
            main(dist, seed=seed, **small)
