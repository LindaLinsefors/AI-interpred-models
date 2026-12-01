"""Pairs (one maximum, one runner-up) with the ages of the two inputs that hold them.

For each of the pairs (M_t, S_t), (M_t, S_{t-1}), (M_{t-1}, S_t), (M_{t-1}, S_{t-1}):
V = E[Var(y | fixed)], y = zeta_runner / w_4, with fixed = the pair, the pair and the ages of its two
inputs, or the pair, the ages and the step t.  Exact conditional resampling as in runner_given_four.py
(population, age layout, helpers).  Ages are counted back from the current step (x_t has age 0).

With the two places given there is no counting factor, so P(t) depends on t only through the number of
inputs that have to lie below the cut.  F = cdf of one input, M' = M_{t-1}, S' = S_{t-1}, x = x_t.
  M_t, S_t at ages aM, aS:      the other t - 1 inputs below S_t.                       P(t) ~ F(S_t)^(t-1)
  M', S' at ages aM', aS':      the other t - 2 earlier inputs below S', x any input.   P(t) ~ F(S')^(t-2)
  M', S_t:  S_t = M' (x is a new maximum, any value above M'): the other t - 1 earlier inputs below M'.
                                                                                        P(t) ~ F(M')^(t-1)
            S_t < M' (then M_t = M'): as the first line.
  M_t, S':  M_t at age 0 (x = M_t is a new maximum): M' anywhere between S' and M_t, at any of the t - 1
            earlier places that S' does not have; the other t - 2 below S'.             P(t) ~ (t-1) F(S')^(t-2)
            M_t older (then M' = M_t): x anywhere below M_t, the other t - 2 below S'.  P(t) ~ F(S')^(t-2)
In every line t runs over the steps 2..9 that are at least as large as the fixed ages.

Run:  python -B runner_pairs_ages.py normal > runner_pairs_ages_normal.txt     (about 3 min; likewise "uniform")
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_given_four import AGE, DIST, TT, describe, draw_ages, natural, y_final   # noqa: E402
from runner_subsets import resample as resample_values                              # noqa: E402

# pair: (value of the maximum, its age, value of the runner-up, its age), as keys of the state dictionary
PAIRS = {"M_t, S_t": ("M", "aM", "S", "aS"), "M_t, S_{t-1}": ("M", "aM", "Sp", "aSp"),
         "M_{t-1}, S_t": ("Mp", "aMp", "S", "aS"), "M_{t-1}, S_{t-1}": ("Mp", "aMp", "Sp", "aSp")}
CHECKED = ("y", "Mp", "Sp", "M", "S", "x", "t", "aM", "aS", "aMp", "aSp", "case0", "case1", "case2")


def states(rng, n, dist):
    s = natural(rng, n, dist)
    s["aM"], s["aS"] = s["top_age"][:, 0], s["top_age"][:, 1]
    return s


def resample(rng, s, K, pair, dist, fix_t):
    """K fresh states (n, K, 10) for every state of s given the pair, the ages of its two inputs and (fix_t) the step."""
    draw, cdf, ppf = DIST[dist]
    n = len(s["t"])
    rep = lambda v: np.repeat(v[:, None], K, 1)
    u = lambda: rng.random((n, K))
    below = lambda c: ppf(u() * cdf(c))
    above = lambda c: -below(-c)
    Mp, Sp, M, S, aM, aS, aMp, aSp = (rep(s[key]) for key in ("Mp", "Sp", "M", "S", "aM", "aS", "aMp", "aSp"))

    def step(cut, power, oldest, coef=1.0):
        """t with P(t) ~ coef(t) F(cut)^power(t) on the steps 2..9 that are at least `oldest` (n,); or the state's own t."""
        if fix_t:
            return rep(s["t"])
        c = np.cumsum(coef * cdf(cut)[:, None] ** power * (TT >= oldest[:, None]), 1)
        return np.minimum(2 + (u()[..., None] * c[:, None, -1:] >= c[:, None, :]).sum(-1), 9)

    def fill(t, cut, pins):
        X = ppf(rng.random((n, K, 10)) * cdf(cut)[:, None, None])    # every input iid below the cut ...
        X[AGE > t[..., None]] = 0                                    # ... nothing before x_0 ...
        for age, v in pins:                                          # ... and the given values at their ages
            np.put_along_axis(X, 9 - age[..., None], v[..., None], -1)
        return X, t

    pick = lambda mask, a, b: (np.where(rep(mask)[..., None], a[0], b[0]), np.where(rep(mask), a[1], b[1]))
    zero, new_max = np.zeros((n, K), int), s["case"] == 2
    window = lambda: fill(step(s["S"], TT - 1, np.maximum(s["aM"], s["aS"])), s["S"], [(aM, M), (aS, S)])
    if pair == "M_t, S_t":
        return window()
    if pair == "M_{t-1}, S_{t-1}":
        return fill(step(s["Sp"], TT - 2, np.maximum(s["aMp"], s["aSp"])), s["Sp"], [(aMp, Mp), (aSp, Sp), (zero, draw(rng, (n, K)))])
    if pair == "M_{t-1}, S_t":                                       # S_t = M_{t-1} exactly at a new maximum
        return pick(new_max, fill(step(s["Mp"], TT - 1, s["aMp"]), s["Mp"], [(aMp, Mp), (zero, above(Mp))]), window())
    if pair == "M_t, S_{t-1}":                                       # M_t has age 0 exactly at a new maximum
        t = step(s["Sp"], TT - 2, s["aSp"], TT - 1)
        between = ppf(cdf(Sp) + u() * (cdf(M) - cdf(Sp)))            # M_{t-1}, somewhere between S_{t-1} and M_t
        fresh = fill(t, s["Sp"], [(aSp, Sp), (draw_ages(rng, 1, t, aSp)[1], between), (zero, M)])
        old = fill(step(s["Sp"], TT - 2, np.maximum(s["aMp"], s["aSp"])), s["Sp"], [(aMp, M), (aSp, Sp), (zero, below(M))])
        return pick(new_max, fresh, old)
    raise ValueError(pair)


def groups(rng, s, K, sampler, fixed, block=25_000, K_check=8):
    """Mean, variance of y and variance of y / M_t in each group; the largest change of a fixed quantity (must be 0);
    z of (group mean - own value) for the quantities that are not fixed."""
    m, v, vr, moved, diff = [], [], [], 0.0, {key: [] for key in CHECKED}
    for i in range(0, len(s["t"]), block):
        sb = {key: a[i:i + block] for key, a in s.items()}
        X, t = sampler(rng, sb)
        d = describe(X.reshape(-1, 10), t.ravel())
        y = y_final(X.reshape(-1, 10))
        m.append(y.reshape(t.shape).mean(1)); v.append(y.reshape(t.shape).var(1, ddof=1))
        vr.append((y / d["M"]).reshape(t.shape).var(1, ddof=1))
        d.update(y=y, aM=d["top_age"][:, 0], aS=d["top_age"][:, 1])
        sb = dict(sb, y=y_final(sb["X"]))
        for c in range(3):
            d[f"case{c}"], sb[f"case{c}"] = (d["case"] == c).astype(float), (sb["case"] == c).astype(float)
        for key in CHECKED:
            g = d[key].reshape(t.shape)[:, :K_check]
            if key in fixed:
                moved = max(moved, np.abs(g - sb[key][:, None]).max())
            else:
                diff[key].append(g.mean(1) - sb[key])
    diff = {key: np.concatenate(a) for key, a in diff.items() if a}
    z = {key: a.mean() / (a.std() / np.sqrt(len(a))) for key, a in diff.items() if a.std() > 0}
    return np.concatenate(m), np.concatenate(v), np.concatenate(vr), moved, z


def main(dist, n_nat=4_000_000, n=200_000, K=32, seed=0):
    rng = np.random.default_rng(seed)
    nat = states(rng, n_nat, dist); y = y_final(nat["X"]); var = y.var()
    s = {key: a[:n] for key, a in nat.items()}
    print(f"\n\n######## inputs iid {dist}; {n_nat:,} natural states, {n:,} groups of K = {K} ########")
    print(f"y over natural states: mean {y.mean():.4f}, variance {var:.4f}")
    print("ratio = y / M_t on the states whose runner-up value of the pair is positive (variance of the ratio there in brackets)")
    print("\n| pair | also fixed | V = E[Var(y given fixed)] | s.e. | V / Var(y) | where x_t is below S_{t-1} | new runner-up | new maximum "
          "| ratio: variance left | check: between + V | check: largest change of a fixed quantity | check: largest abs z | which |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    allz = []
    for pair, (kM, kaM, kS, kaS) in PAIRS.items():
        value_keys = tuple(k for k in ("Mp", "Sp", "M", "S") if k in (kM, kS))
        pos, big = s[kS] > 0, nat[kS] > 0
        var_ratio = (y[big] / nat["M"][big]).var()
        runs = (("nothing", lambda r, sb: resample_values(r, sb, K, value_keys, dist), (kM, kS)),
                ("their ages", lambda r, sb: resample(r, sb, K, pair, dist, False), (kM, kS, kaM, kaS)),
                ("their ages and t", lambda r, sb: resample(r, sb, K, pair, dist, True), (kM, kS, kaM, kaS, "t")))
        for label, sampler, fixed in runs:
            m, v, vr, moved, z = groups(rng, s, K, sampler, fixed)
            worst = max(z, key=lambda key: abs(z[key])); allz += list(z.values())
            print(f"| {pair} | {label} | {v.mean():.4f} | {v.std() / np.sqrt(n):.4f} | {v.mean() / var:.4f} | "
                  + " | ".join(f"{v[s['case'] == c].mean():.3f}" for c in range(3))
                  + f" | {vr[pos].mean() / var_ratio:.4f} ({var_ratio:.3f}) | {m.var() - v.mean() / K + v.mean():.4f} | {moved:.1e} | {abs(z[worst]):.2f} | {worst} |", flush=True)
    allz = np.abs(allz)
    print(f"checks: {len(allz)} values of z, {np.sum(allz > 2)} above 2 and {np.sum(allz > 3)} above 3 (by chance about {0.0455 * len(allz):.0f} and {0.0027 * len(allz):.1f};"
          f" values for one quantity share the natural states).  'between + V' must equal the variance of y over the {n:,} states of the groups, {y[:n].var():.4f}.")


if __name__ == "__main__":                                           # python -B runner_pairs_ages.py normal|uniform [n]
    small = dict(n_nat=400_000, n=int(sys.argv[2]), K=8) if len(sys.argv) > 2 else {}
    main(sys.argv[1], seed={"normal": 0, "uniform": 5}[sys.argv[1]], **small)
