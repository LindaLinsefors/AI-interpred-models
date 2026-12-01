"""Stratified exactness test of the lead's resample() (runner_pairs_one_age.py), without any tolerance.

N natural states; each gets ONE fresh state from resample().  If resample draws from the exact conditional
distribution given the fixed quantities, then inside every stratum defined by the fixed quantities alone
(fixed age x quartile of the runner-up value x half of the maximum value x "S_t = M_{t-1}" x step when fixed)
the fresh states and the natural states have the same distribution.  Tested per stratum and summed:
  chi-square (natural against fresh counts) for the step t, the age that is not fixed, the case, and the
  joint cell (t, free age, case); paired z for y and y^2 (fresh - natural).
The two-sample chi-square treats the two samples as independent; they share the fixed quantities, so it is
slightly conservative.  The same test is run on deliberately broken copies of resample ("mutants") to show
that it has the power to see an error in a counting factor, a power of F, the odds, or other().

Run:  python -B v9_tables.py normal 3000000 > v9_tables_normal.txt         (replicate without mutants: add a seed, e.g. 32;
      v9_tables_normal_rep.txt was made with seed 32 before that switch worked, so it repeats the mutants)
"""
import inspect
import sys
import types
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import v9_lib as L                                                   # noqa: E402
import runner_pairs_one_age as lead                                  # noqa: E402

SRC = inspect.getsource(lead)
MUTANTS = [  # (name, pair, which, old text, new text)
    ("counting factor t instead of (t or t - 1)", "M_{t-1}, S_t", "S", 'TT - (s["aS"][:, None] >= 1))', "TT)"),
    ("power t - 2 instead of t - 1 (NOT an error: a constant factor F cancels in P(t); must pass)", "M_{t-1}, S_t", "S",
     'step(s["S"], TT - 1, s["aS"], TT - (', 'step(s["S"], TT - 2, s["aS"], TT - ('),
    ("power t / 2 instead of t - 1", "M_{t-1}, S_t", "S", 'step(s["S"], TT - 1, s["aS"], TT - (', 'step(s["S"], 0.5 * TT, s["aS"], TT - ('),
    ("S_t = M_{t-1} branch: counting factor t instead of 1", "M_{t-1}, S_t", "M", 'step(s["Mp"], TT - 1, s["aMp"], 1.0)', 'step(s["Mp"], TT - 1, s["aMp"], TT)'),
    ("M_t older branch: counting factor 1 instead of t - 1", "M_t, S_{t-1}", "M", 't = step(s["Sp"], TT - 2, s["aM"], TT - 1)', 't = step(s["Sp"], TT - 2, s["aM"], 1.0)'),
    ("other() excludes age 1 when S_t has age 0", "M_{t-1}, S_t", "S", "(other(1, t, aS), M)]))", "(draw_ages(rng, 1, t, np.maximum(aS, 1))[1], M)]))"),
    ("counting factor t - 1 instead of t (t - 1)", "M_t, S_{t-1}", "M", "np.full(n, 2), TT * (TT - 1))", "np.full(n, 2), TT - 1)"),
    ("odds 1 : 1 instead of F(M_t) : F(M_t) - F(S_{t-1})", "M_t, S_{t-1}", "S", "u() * (2 * cdf(M) - cdf(Sp)) < cdf(M)", "u() < 0.5"),
    ("no counting factor (1 instead of t)", "M_t, S_t", "M", 's["aM"] if a_max else s["aS"], TT)', 's["aM"] if a_max else s["aS"], 1.0)'),
    ("no counting factor (1 instead of t)", "M_t, S_t", "S", 's["aM"] if a_max else s["aS"], TT)', 's["aM"] if a_max else s["aS"], 1.0)'),
    ("no counting factor (1 instead of t - 1)", "M_{t-1}, S_{t-1}", "S", 's["aMp"] if which == "M" else s["aSp"], TT - 1)', 's["aMp"] if which == "M" else s["aSp"], 1.0)'),
    ("lower limit of t ignored", "M_{t-1}, S_{t-1}", "M", "* (TT >= oldest[:, None]), 1)", "* (TT >= 0 * oldest[:, None]), 1)"),
]


def mutant(old, new):
    assert SRC.count(old) == 1, old
    mod = types.ModuleType("mutant"); mod.__file__ = lead.__file__
    exec(compile(SRC.replace(old, new), "mutant", "exec"), mod.__dict__)
    return mod.resample


def strat_chi(strata, a, b, ncell):
    """Sum over strata of the two-sample chi-square of the cell counts a (natural) against b (fresh)."""
    S = strata.max() + 1
    ca = np.bincount(strata * ncell + a, minlength=S * ncell).reshape(S, ncell).astype(float)
    cb = np.bincount(strata * ncell + b, minlength=S * ncell).reshape(S, ncell).astype(float)
    small = (ca + cb) < 20                                           # lump the rare cells of a stratum into one
    ca = np.column_stack([np.where(small, 0, ca), (ca * small).sum(1)]); cb = np.column_stack([np.where(small, 0, cb), (cb * small).sum(1)])
    tot = ca + cb; used = tot > 0
    stat = (np.where(used, (ca - cb) ** 2 / np.where(used, tot, 1), 0)).sum()      # equal sample sizes: sum (a - b)^2 / (a + b)
    df = (used.sum(1) - 1).clip(0).sum()
    return stat, df, chi2.sf(stat, df) if df else np.nan


def strat_z(strata, d):
    """Paired differences d: z of the mean in every stratum with at least 200 states; p of the sum of z^2."""
    n = np.bincount(strata); m = np.bincount(strata, d) / np.maximum(n, 1); v = np.bincount(strata, d ** 2) / np.maximum(n, 1) - m ** 2
    ok = (n >= 200) & (v > 0)
    z = m[ok] / np.sqrt(v[ok] / n[ok])
    return np.abs(z).max(), ok.sum(), chi2.sf((z ** 2).sum(), ok.sum()), d.mean() / (d.std() / np.sqrt(len(d)))


def test(fn, q, yn, pair, which, fix_t, dist, rng, block=250_000):
    kM, kaM, kS, kaS = L.KEYS[pair]
    ka, kfree = (kaM, kaS) if which == "M" else (kaS, kaM)
    N = len(yn); Xr = np.empty((N, 10)); tr = np.empty(N, int)
    for i in range(0, N, block):
        X, t = fn(rng, {k: v[i:i + block] for k, v in q.items()}, 1, pair, dist, which, fix_t)
        Xr[i:i + block], tr[i:i + block] = X[:, 0], t[:, 0]
    r = L.quantities(Xr, tr); yr = L.y_of(Xr)
    moved = max(np.abs(r[k] - q[k]).max() for k in (kM, kS, ka) + (("t",) if fix_t else ()))
    rank = lambda v, nb: np.minimum((np.argsort(np.argsort(v)) * nb // N), nb - 1)
    fine = q[ka] + 10 * (rank(q[kS], 4) + 4 * (rank(q[kM], 2) + 2 * (q["S"] == q["Mp"]))) if pair == "M_{t-1}, S_t" else q[ka] + 10 * (rank(q[kS], 4) + 4 * rank(q[kM], 2))
    coarse = q[ka] + 10 * (q["S"] == q["Mp"]) if pair == "M_{t-1}, S_t" else q[ka].copy()
    if fix_t:
        fine, coarse = fine * 8 + q["t"] - 2, coarse * 8 + q["t"] - 2
    cell = lambda d: (d["t"] - 2) * 30 + d[kfree] * 3 + d["case"]
    out = [strat_chi(fine, q["t"] - 2, r["t"] - 2, 8), strat_chi(fine, q[kfree], r[kfree], 10), strat_chi(fine, q["case"], r["case"], 3),
           strat_chi(coarse, cell(q), cell(r), 240)]
    zy, zy2 = strat_z(fine, yr - yn), strat_z(fine, yr ** 2 - yn ** 2)
    return moved, out, zy, zy2


def line(label, res):
    moved, out, zy, zy2 = res
    chi = " | ".join(f"{s:.0f} / {df} (p {p:.3g})" if df else "-" for s, df, p in out)
    return (f"| {label} | {moved:.1e} | {chi} | {zy[0]:.2f} of {zy[1]} (p {zy[2]:.3g}; all states z {zy[3]:+.2f}) | {zy2[0]:.2f} of {zy2[1]} (p {zy2[2]:.3g}; all states z {zy2[3]:+.2f}) |"), \
        [p for _, df, p in out if df] + [zy[2], zy2[2]]


def main(dist, N, seed=31, mutants=True):
    rng = np.random.default_rng(seed)
    X, t = L.natural(rng, N, dist)
    q = L.quantities(X, t); yn = L.y_of(X)
    print(f"######## inputs iid {dist}; {N:,} natural states, one fresh state each; Var(y) = {yn.var():.4f} ########")
    head = ("| pair | fixed | largest change of a fixed quantity | chi2 / df: step t | age that is not fixed | case | joint (t, free age, case) "
            "| y: largest abs z over strata (p of the sum of z^2) | y^2: same |\n|---|---|---|---|---|---|---|---|---|")
    print("\nTHE LEAD'S resample\n" + head)
    allp = []
    for pair, which in L.COMBOS:
        for fix_t in (False, True):
            lab = pair.split(", ")[which == "S"]
            text, p = line(f"{pair} | age of {lab}" + (" and t" if fix_t else ""), test(lead.resample, q, yn, pair, which, fix_t, dist, rng))
            print(text, flush=True); allp += p
    allp = np.array(allp)
    print(f"\n{len(allp)} p-values for the lead's resample: smallest {allp.min():.3g}, {np.sum(allp < 0.01)} below 0.01 (by chance {0.01 * len(allp):.1f}); "
          f"Bonferroni 5% level {0.05 / len(allp):.1e}")
    if not mutants:
        return
    print("\nMUTANTS (broken on purpose; the test must reject them)\n" + head)
    for name, pair, which, old, new in MUTANTS:
        text, _ = line(f"{pair} | age of {pair.split(', ')[which == 'S']}: {name}", test(mutant(old, new), q, yn, pair, which, False, dist, rng))
        print(text, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *([int(sys.argv[3]), False] if len(sys.argv) > 3 else []))   # a third argument: another seed, no mutants
