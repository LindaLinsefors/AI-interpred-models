"""Pairs (one maximum, one runner-up) with the age of only one of their two inputs.

For each of the pairs (M_t, S_t), (M_t, S_{t-1}), (M_{t-1}, S_t), (M_{t-1}, S_{t-1}):
V = E[Var(y | fixed)], y = zeta_runner / w_4, with fixed = the pair and the age of the input that holds
its maximum, or the pair and the age of the input that holds its runner-up; each with the step t free
and with t fixed.  Method, population and helpers as in runner_pairs_ages.py.

Ages are counted back from the current step t: the input x_{t-a} has age a, and x_t has age 0.
  age of M_t      a with x_{t-a} = M_t,      in 0..t        age of M_{t-1}   a with x_{t-a} = M_{t-1},  in 1..t
  age of S_t      a with x_{t-a} = S_t,      in 0..t        age of S_{t-1}   a with x_{t-a} = S_{t-1},  in 1..t

The value whose age is free sits at any place it may have, all equally likely, and the number of such
places enters P(t).  F = cdf of one input, M' = M_{t-1}, S' = S_{t-1}, x = x_t.
  M_t, S_t      one age fixed: the other value at any of the t other places of x_0..x_t.    P(t) ~ t F(S_t)^(t-1)
  M', S'        one age fixed: the other value at any of the t - 1 other earlier places.    P(t) ~ (t-1) F(S')^(t-2)
  M', S_t       S_t = M' (x is a new maximum): one input, so one age gives the other (as in runner_pairs_ages.py).
                S_t < M', age of M':  S_t at any of the t other places.                     P(t) ~ t F(S_t)^(t-1)
                S_t < M', age of S_t: M' at any earlier place that S_t does not have:
                                      t places if S_t has age 0, else t - 1.                P(t) ~ (t or t-1) F(S_t)^(t-1)
  M_t, S'       age of M_t = 0 (x = M_t is a new maximum): S' and M' (between S' and M_t) at any two
                                      earlier places.                                       P(t) ~ t (t-1) F(S')^(t-2)
                age of M_t > 0 (M' = M_t): S' at any of the t - 1 other earlier places, x below M_t.
                                                                                            P(t) ~ (t-1) F(S')^(t-2)
                age of S':  M_t at any of the t - 1 other earlier places with x below it, or x = M_t with M'
                            between S' and M_t at any of those places; odds F(M_t) : F(M_t) - F(S').
                                                                                            P(t) ~ (t-1) F(S')^(t-2)
In every line t runs over the steps 2..9 that are at least as large as the fixed age.

Run:  python -B runner_pairs_one_age.py normal > runner_pairs_one_age_normal.txt    (about 5 min; likewise "uniform")
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_given_four import AGE, DIST, TT, draw_ages, y_final                      # noqa: E402
from runner_pairs_ages import PAIRS, groups, states                                 # noqa: E402


def resample(rng, s, K, pair, dist, which, fix_t):
    """K fresh states (n, K, 10) for every state of s, given the pair, the age of its maximum (which = "M")
    or of its runner-up (which = "S"), and (fix_t) the step."""
    draw, cdf, ppf = DIST[dist]
    n = len(s["t"])
    rep = lambda v: np.repeat(v[:, None], K, 1)
    u = lambda: rng.random((n, K))
    below = lambda c: ppf(u() * cdf(c))
    above = lambda c: -below(-c)
    Mp, Sp, M, S, aM, aS, aMp, aSp = (rep(s[key]) for key in ("Mp", "Sp", "M", "S", "aM", "aS", "aMp", "aSp"))

    def step(cut, power, oldest, coef):
        """t with P(t) ~ coef(t) F(cut)^power(t) on the steps 2..9 that are at least `oldest` (n,); or the state's own t."""
        if fix_t:
            return rep(s["t"])
        c = np.cumsum(coef * cdf(cut)[:, None] ** power * (TT >= oldest[:, None]), 1)
        return np.minimum(2 + (u()[..., None] * c[:, None, -1:] >= c[:, None, :]).sum(-1), 9)

    def other(lo, t, taken):
        """An age uniform on lo..t that differs from `taken` (which may lie outside lo..t)."""
        return np.where(taken >= lo, draw_ages(rng, lo, t, np.maximum(taken, lo))[1], draw_ages(rng, lo, t)[0])

    def fill(t, cut, pins):
        X = ppf(rng.random((n, K, 10)) * cdf(cut)[:, None, None])    # every input iid below the cut ...
        X[AGE > t[..., None]] = 0                                    # ... nothing before x_0 ...
        for age, v in pins:                                          # ... and the given values at their ages
            np.put_along_axis(X, 9 - age[..., None], v[..., None], -1)
        return X, t

    pick = lambda mask, a, b: (np.where(rep(mask)[..., None], a[0], b[0]), np.where(rep(mask), a[1], b[1]))
    zero, new_max = np.zeros((n, K), int), s["case"] == 2
    between = lambda: ppf(cdf(Sp) + u() * (cdf(M) - cdf(Sp)))        # an M_{t-1} between S_{t-1} and M_t

    def window(a_max):                                               # M_t, S_t with one age given (a_max: of M_t, or None)
        t = step(s["S"], TT - 1, s["aM"] if a_max else s["aS"], TT)
        return fill(t, s["S"], [(aM, M), (other(0, t, aM), S)] if a_max else [(aS, S), (other(0, t, aS), M)])

    if pair == "M_t, S_t":
        return window(which == "M")
    if pair == "M_{t-1}, S_{t-1}":
        t = step(s["Sp"], TT - 2, s["aMp"] if which == "M" else s["aSp"], TT - 1)
        pins = [(aMp, Mp), (other(1, t, aMp), Sp)] if which == "M" else [(aSp, Sp), (other(1, t, aSp), Mp)]
        return fill(t, s["Sp"], pins + [(zero, draw(rng, (n, K)))])
    if pair == "M_{t-1}, S_t":
        same = fill(step(s["Mp"], TT - 1, s["aMp"], 1.0), s["Mp"], [(aMp, Mp), (zero, above(Mp))])     # S_t = M_{t-1}: one input
        if which == "M":
            return pick(new_max, same, window(True))                 # otherwise M_t = M_{t-1} at its age, S_t anywhere else
        t = step(s["S"], TT - 1, s["aS"], TT - (s["aS"][:, None] >= 1))
        return pick(new_max, same, fill(t, s["S"], [(aS, S), (other(1, t, aS), M)]))
    if pair == "M_t, S_{t-1}":
        if which == "M":                                             # age 0: x_t = M_t is a new maximum
            t = step(s["Sp"], TT - 2, np.full(n, 2), TT * (TT - 1))
            a, b = draw_ages(rng, 1, t)
            fresh = fill(t, s["Sp"], [(a, Sp), (b, between()), (zero, M)])
            t = step(s["Sp"], TT - 2, s["aM"], TT - 1)
            return pick(new_max, fresh, fill(t, s["Sp"], [(aM, M), (other(1, t, aM), Sp), (zero, below(M))]))
        old = u() * (2 * cdf(M) - cdf(Sp)) < cdf(M)                  # M_t was there already; else x_t = M_t
        t = step(s["Sp"], TT - 2, s["aSp"], TT - 1)
        return fill(t, s["Sp"], [(aSp, Sp), (other(1, t, aSp), np.where(old, M, between())), (zero, np.where(old, below(M), M))])
    raise ValueError(pair)


def main(dist, n_nat=4_000_000, n=200_000, K=32, seed=0):
    rng = np.random.default_rng(seed + 77)
    nat = states(np.random.default_rng(seed), n_nat, dist); y = y_final(nat["X"]); var = y.var()   # the same states as runner_pairs_ages.py
    s = {key: a[:n] for key, a in nat.items()}
    print(f"\n\n######## inputs iid {dist}; {n_nat:,} natural states, {n:,} groups of K = {K} ########")
    print(f"y over natural states: mean {y.mean():.4f}, variance {var:.4f}")
    print("ratio = y / M_t on the states whose runner-up value of the pair is positive (variance of the ratio there in brackets)")
    print("\n| pair | also fixed | V = E[Var(y given fixed)] | s.e. | V / Var(y) | where x_t is below S_{t-1} | new runner-up | new maximum "
          "| ratio: variance left | check: between + V | check: largest change of a fixed quantity | check: largest abs z | which |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    allz = []
    for pair, (kM, kaM, kS, kaS) in PAIRS.items():
        pos, big = s[kS] > 0, nat[kS] > 0
        var_ratio = (y[big] / nat["M"][big]).var()
        for which, kage in (("M", kaM), ("S", kaS)):
            for fix_t in (False, True):
                label = f"age of {pair.split(', ')[which == 'S']}" + (" and t" if fix_t else "")
                sampler = lambda r, sb: resample(r, sb, K, pair, dist, which, fix_t)
                m, v, vr, moved, z = groups(rng, s, K, sampler, (kM, kS, kage) + (("t",) if fix_t else ()))
                worst = max(z, key=lambda key: abs(z[key])); allz += list(z.values())
                print(f"| {pair} | {label} | {v.mean():.4f} | {v.std() / np.sqrt(n):.4f} | {v.mean() / var:.4f} | "
                      + " | ".join(f"{v[s['case'] == c].mean():.3f}" for c in range(3))
                      + f" | {vr[pos].mean() / var_ratio:.4f} ({var_ratio:.3f}) | {m.var() - v.mean() / K + v.mean():.4f} | {moved:.1e} | {abs(z[worst]):.2f} | {worst} |", flush=True)
    allz = np.abs(allz)
    print(f"checks: {len(allz)} values of z, {np.sum(allz > 2)} above 2 and {np.sum(allz > 3)} above 3 (by chance about {0.0455 * len(allz):.0f} and {0.0027 * len(allz):.1f};"
          f" values for one quantity share the natural states).  'between + V' must equal the variance of y over the {n:,} states of the groups, {y[:n].var():.4f}.")


if __name__ == "__main__":                                           # python -B runner_pairs_one_age.py normal|uniform [n]
    small = dict(n_nat=400_000, n=int(sys.argv[2]), K=8) if len(sys.argv) > 2 else {}
    main(sys.argv[1], seed={"normal": 0, "uniform": 5}[sys.argv[1]], **small)
