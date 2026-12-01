"""Three facts that together prove that runner_subsets.resample draws from the population given q, for each subset q:
  (1) the fresh states have exactly the values of q of the state they were made from   (lead's own check, repeated in B);
  (2) resample uses nothing of a state but q   (part A: all else replaced by NaN, same random seed, same output);
  (3) fresh states made from natural states are again distributed like natural states   (part B).
A kernel that depends on q only, keeps q and leaves the population unchanged is the conditional distribution given q.

Part C shows that test B fails for deliberately wrong samplers (and what the lead's own checks say about them).
Part D: s.e. of the "rise of V" from paired groups.   Part E: does y depend on x_t at a new maximum?

Run:  python -B v5_pooled.py > v5_pooled.txt                  (normal inputs, all parts; several minutes)
      python -B v5_pooled.py uniform > v5_pooled_uniform.txt  (uniform inputs, parts A and B)
      python -B v5_pooled.py rep > v5_pooled_rep.txt          (part B again: other seeds, own natural states for every subset)
"""
import sys
from itertools import combinations

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import chi2_contingency

from v5_lib import KEYS, mutant, natural, poisoned, rs, stratum, values, y_final

DIST = "uniform" if "uniform" in sys.argv else "normal"
SUBSETS = [f for k in (4, 3, 2, 1) for f in combinations(KEYS, k)]
name = lambda f: ", ".join(rs.NAME[k] for k in f)


def part_a(n=200_000, K=2):
    print("\n## A. resample() uses only q: output with everything else poisoned (NaN, relabelled case, t = 2) against the output on the true states, same seed")
    print("| fixed | strata (cases that q cannot tell apart) | rows that differ, case label = lowest of stratum | same, label = highest | NaN in output |")
    print("|---|---|---|---|---|")
    _, s = natural(np.random.default_rng(11), n, dist=DIST)
    for f in SUBSETS:
        X0, t0 = rs.resample(np.random.default_rng(7), s, K, f, DIST)
        bad = []
        for label in (min, max):
            X1, t1 = rs.resample(np.random.default_rng(7), poisoned(s, f, label), K, f, DIST)
            bad.append(int(((X0 != X1).any((1, 2)) | (t0 != t1).any(1)).sum()))
        print(f"| {name(f)} | {sorted(set(stratum(f, c) for c in range(3)))} | {bad[0]} | {bad[1]} | {int(np.isnan(X0).sum())} |")


def p_two(a, b):
    """chi-square p-value that two samples of integer codes have one distribution (rare codes lumped together)."""
    codes, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    tab = np.array([np.bincount(inv[:len(a)], minlength=len(codes)), np.bincount(inv[len(a):], minlength=len(codes))])
    rare = tab.sum(0) < 20
    tab = np.column_stack([tab[:, ~rare], tab[:, rare].sum(1)]) if rare.any() else tab
    return chi2_contingency(tab[:, tab.sum(0) > 0])[1], tab.shape[1]


def codes(v, y, e):
    b = lambda key, a: np.searchsorted(e[key], a)
    tc = (v["t"] - 2) * 3 + v["case"]
    return {"t, case, ages of M_(t-1), S_(t-1)": tc * 100 + v["aMp"] * 10 + v["aSp"],
            "t, case, y (20 bins)": tc * 20 + b("y", y),
            "t, M_(t-1), S_(t-1), x_t (5 bins each)": (((v["t"] - 2) * 5 + b("Mp", v["Mp"])) * 5 + b("Sp", v["Sp"])) * 5 + b("x", v["x"]),
            "case, M_t, S_t (6 bins each), y (8 bins)": ((v["case"] * 6 + b("M", v["M"])) * 6 + b("S", v["S"])) * 8 + b("y8", y)}


def reference(n=4_000_000, seed=101):
    X, v = natural(np.random.default_rng(seed), n, ages=True, dist=DIST)
    y = y_final(X)
    q = lambda a, k: np.quantile(a, np.arange(1, k) / k)
    e = dict(y=q(y, 20), y8=q(y, 8), Mp=q(v["Mp"], 5), Sp=q(v["Sp"], 5), x=q(v["x"], 5), M=q(v["M"], 6), S=q(v["S"], 6))
    return codes(v, y, e), y, e


def pooled(mod, f, ref, n=2_000_000, seed=21):
    """One fresh state per natural state; compared with an independent natural sample."""
    rng = np.random.default_rng(seed)
    _, s = natural(rng, n, dist=DIST)
    X, t = mod.resample(rng, s, 1, f, DIST)
    v = values(X[:, 0], t[:, 0], ages=True); y = y_final(X[:, 0])
    moved = max(np.abs(v[k] - s[k]).max() for k in f)
    ps = [p_two(c, ref[0][key])[0] for key, c in codes(v, y, ref[2]).items()]
    zm = (y.mean() - ref[1].mean()) / np.sqrt(y.var() / n + ref[1].var() / len(ref[1]))
    se_var = lambda a: np.sqrt((((a - a.mean()) ** 4).mean() - a.var() ** 2) / len(a))
    zv = (y.var() - ref[1].var()) / np.hypot(se_var(y), se_var(ref[1]))
    return moved, ps, zm, zv


def part_b(ref, seed0=None):
    """seed0 None: every subset starts from the same 2,000,000 natural states (seed 21); else subset i from its own (seed0 + i)."""
    print(f"\n## B. fresh states (one per natural state, 2,000,000 natural states) against {len(ref[1]):,} independent natural states (reviewer's generator)"
          + ("; every row starts from the same natural states, so the rows are correlated" if seed0 is None else "; every row starts from its own natural states"))
    print("p = chi-square two-sample test on the joint cells named in the header; z = difference of mean / variance of y in s.e.")
    print("| fixed | largest change of a fixed value | p: " + " | p: ".join(ref[0]) + " | z mean y | z var y |")
    print("|---|---|---|---|---|---|---|---|")
    allp = []
    for i, f in enumerate(SUBSETS):
        moved, ps, zm, zv = pooled(rs, f, ref, **({} if seed0 is None else dict(seed=seed0 + i))); allp += ps
        print(f"| {name(f)} | {moved:.1e} | " + " | ".join(f"{p:.3f}" for p in ps) + f" | {zm:+.2f} | {zv:+.2f} |")
    allp = np.array(allp)
    print(f"{len(allp)} p-values: smallest {allp.min():.4f} (Bonferroni: {min(1, allp.min() * len(allp)):.3f}), {np.sum(allp < 0.05)} below 0.05 (expected {0.05 * len(allp):.1f})")


MUTANTS = [  # what is wrong, source replacement, subsets it touches
    ("coin 0.53 : 0.47 instead of 1 : 1", ("u() < 0.5,", "u() < 0.53,"), [("Sp", "M", "S"), ("Sp", "S")]),
    ("window piece with M_t in the prefix: P(t) with (t+1) places for M_t instead of t", ("(TT + 1 - lo) * (TT if two else 1)", "(TT + 1) * (TT if two else 1)"), [("Mp", "M", "S")]),
    ("{S_(t-1), M_t}: odds 1 : 1 instead of F(M_t) : F(M_t) - F(S_(t-1))", ("old = u() * (2 * cdf(M) - cdf(Sp)) < cdf(M)", "old = u() < 0.5"), [("Sp", "M")]),
    ("prefix piece: P(t) with (t+1) t places instead of t (t-1)", ("TT * (TT - 1) if two", "(TT + 1) * TT if two"), [("Mp", "Sp", "M", "S")]),
    ("prefix piece: F(S_(t-1))^(t-1) instead of ^(t-2)  (NOT an error: a factor F that is the same for every t)", ("TT - 2 if two else TT - 1", "TT - 1 if two else TT - 1"), [("Mp", "Sp", "M", "S")]),
    ("prefix piece with M_(t-1) only: (t+1) places instead of t", ("TT * (TT - 1) if two else TT,", "TT * (TT - 1) if two else TT + 1,"), [("Mp", "M")]),
    ("{M_(t-1), S_(t-1), M_t}, M_t = M_(t-1): x_t below S_(t-1) instead of below M_(t-1)", ("x, below(Mp)))", "x, below(Sp)))"), [("Mp", "Sp", "M")]),
    ("window piece: S_t never at age 0", ("draw_ages(rng, 0, t, aM)[1]", "draw_ages(rng, 1, t, aM)[1]"), [("M", "S")]),
]


def part_c(ref, n=100_000, K=32):
    print("\n## C. deliberately wrong samplers: does test B reject them, and what do the lead's own checks (groups(), 100,000 groups of 32; the lead's full run has 200,000, so its z would be 1.4 times larger) say?")
    print("| what is wrong | fixed | test B: smallest of the four p | test B: z var y | V of the wrong sampler | V of the lead's sampler | lead's check 'between + V' wrong / right | lead's check: largest abs z (which), wrong | same, right |")
    print("|---|---|---|---|---|---|---|---|---|")
    X, s = natural(np.random.default_rng(31), n, ages=True); s["X"] = X
    for what, repl, subsets in MUTANTS:
        mod = mutant(repl)
        for f in subsets:
            _, ps, _, zv = pooled(mod, f, ref)
            out = []
            for m_ in (mod, rs):
                m, v, moved, z = m_.groups(np.random.default_rng(41), s, K, f, "normal")
                worst = max(z, key=lambda key: abs(z[key]))
                out.append((v.mean(), m.var() - v.mean() / K + v.mean(), abs(z[worst]), worst))
            print(f"| {what} | {name(f)} | {min(ps):.1e} | {zv:+.1f} | {out[0][0]:.4f} | {out[1][0]:.4f} | {out[0][1]:.4f} / {out[1][1]:.4f} "
                  f"| {out[0][2]:.1f} ({out[0][3]}) | {out[1][2]:.1f} ({out[1][3]}) |")
    print(f"(variance of y over the {n:,} natural states of these groups: {y_final(s['X']).var():.4f})")


def part_d(n=100_000, K=32):
    print(f"\n## D. rise of V when one value is removed: paired over the same {n:,} natural states (lead's groups(), K = {K})")
    print("| removed | V without it | V all four | rise | s.e. as the lead computes it (hypot) | s.e. of the paired difference | correlation of the two per-group variances |")
    print("|---|---|---|---|---|---|---|")
    X, s = natural(np.random.default_rng(51), n, ages=True); s["X"] = X
    rng = np.random.default_rng(52)
    v4 = rs.groups(rng, s, K, KEYS, "normal")[1]
    for key in KEYS:
        v3 = rs.groups(rng, s, K, tuple(k for k in KEYS if k != key), "normal")[1]
        d = v3 - v4
        print(f"| {rs.NAME[key]} | {v3.mean():.4f} | {v4.mean():.4f} | {d.mean():+.4f} | {np.hypot(v3.std(), v4.std()) / np.sqrt(n):.4f} "
              f"| {d.std() / np.sqrt(n):.4f} | {np.corrcoef(v3, v4)[0, 1]:.3f} |")


def part_e(n=400_000, K=16):
    print("\n## E. y at a new maximum as a function of x_t alone (prefix x_0..x_{t-1} held, x_t redrawn above M_(t-1), K = 16 per state)")
    rng = np.random.default_rng(61)
    X, v = natural(rng, n)
    for c, label in ((2, "new maximum: x_t redrawn above M_(t-1)"), (0, "below: x_t redrawn below S_(t-1)")):
        g = v["case"] == c
        Xg = np.repeat(X[g][:, None], K, 1)
        F = ndtr(v["Mp"][g] if c == 2 else v["Sp"][g])[:, None]
        u = rng.random((g.sum(), K))
        Xg[..., 9] = ndtri(F + u * (1 - F)) if c == 2 else ndtri(u * F)
        y = y_final(Xg.reshape(-1, 10)).reshape(-1, K)
        xc, yc = Xg[..., 9] - Xg[..., 9].mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        print(f"{label}: {g.sum():,} states; Var(y) over these states {y_final(X[g]).var():.4f}; "
              f"mean over states of Var(y | prefix) {y.var(1, ddof=1).mean():.5f}; pooled slope dy/dx_t {(xc * yc).sum() / (xc ** 2).sum():+.4f}; "
              f"share of states where y changes by more than 0.01 over the draws: {(np.ptp(y, 1) > 0.01).mean():.4f}")


if __name__ == "__main__":
    print(f"######## inputs iid {DIST} ########")
    if "quick" in sys.argv:                                          # quick test of the code: python -B v5_pooled.py quick
        part_a(20_000); part_e(20_000); ref = reference(200_000)
        pooled.__defaults__ = (100_000, 21); part_b(ref); part_d(5_000); part_c(ref, 5_000)
    elif "rep" in sys.argv:                                          # test B again with other seeds
        part_b(reference(8_000_000, 202), 300)
    elif DIST == "uniform":
        part_a(); part_b(reference())
    else:
        part_a(); part_e(); ref = reference(); part_b(ref); part_d(); part_c(ref)
