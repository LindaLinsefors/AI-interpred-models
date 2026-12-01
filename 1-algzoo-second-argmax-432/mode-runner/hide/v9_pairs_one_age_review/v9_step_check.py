"""Replication of one suspicious line of v9_brute_uniform.txt: target M_{t-1} = S_t = 0.68 with the age of S_t = 3.
There the two fillings of the unfixed quantities gave different step distributions (p < 0.0005) in one draw of
K = 400,000.  Here: the step distribution of resample() for both fillings, K = 4,000,000, three repeats each,
against the exact P(t) ~ F(M_{t-1})^(t-1) on t = 3..9, and (all targets) against the exact P(t) of my own derivation.

Run:  python -B v9_step_check.py > v9_step_check.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chisquare

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent))
import v9_lib as L                                                   # noqa: E402
from runner_given_four import DIST                                   # noqa: E402
from runner_pairs_one_age import resample                            # noqa: E402

TT = np.arange(2, 10)


def exact_pt(tg, dist):
    """P(t = 2..9) given the target, from the reviewer's derivation (not from the lead's code)."""
    F = DIST[dist][1]
    pair, which, a = tg["pair"], tg["which"], tg["age"]
    if pair == "M_t, S_t":                                           # the other value at one of t other places
        wgt = TT * F(tg["vrun"]) ** (TT - 1.0)
    elif pair == "M_{t-1}, S_{t-1}":                                 # the other value at one of t - 1 other earlier places
        wgt = (TT - 1) * F(tg["vrun"]) ** (TT - 2.0)
    elif pair == "M_{t-1}, S_t":
        if tg["equal"]:                                              # one input; the t - 1 other earlier inputs below it
            wgt = F(tg["vmax"]) ** (TT - 1.0)
        elif which == "M":                                           # S_t at one of the t other places
            wgt = TT * F(tg["vrun"]) ** (TT - 1.0)
        else:                                                        # M_{t-1} at an earlier place that S_t does not have
            wgt = (TT - (a >= 1)) * F(tg["vrun"]) ** (TT - 1.0)
    elif which == "M":                                               # M_t, S_{t-1}: M_t new (two free places) or old (one)
        wgt = (TT * (TT - 1) if a == 0 else TT - 1) * F(tg["vrun"]) ** (TT - 2.0)
    else:
        wgt = (TT - 1) * F(tg["vrun"]) ** (TT - 2.0)
    wgt = wgt * (TT >= a)
    return wgt / wgt.sum()


def main():
    rng = np.random.default_rng(5)
    print("1. the suspicious target, K = 4,000,000 per line")
    tg = [t for t in L.targets("uniform") if t["equal"] and t["which"] == "S"][0]
    ex = exact_pt(tg, "uniform")
    print(f"   {L.name(tg)}; exact P(t = 2..9) = {np.round(ex, 4)}")
    for rep in range(3):
        for v in (0, 1):
            _, t = resample(rng, L.one_row(tg, v, "uniform"), 4_000_000, tg["pair"], "uniform", tg["which"], False)
            c = np.bincount(t.ravel(), minlength=10)[2:]
            ok = ex > 0
            print(f"   repeat {rep}, filling {v}: {np.round(c / c.sum(), 4)}  chi-square against exact: p = {chisquare(c[ok], ex[ok] * c.sum())[1]:.3f}")

    print("\n2. every target: step distribution of resample (K = 2,000,000, filling 0) against the exact P(t) of my derivation")
    ps = []
    for dist in ("normal", "uniform"):
        for tg in L.targets(dist):
            ex = exact_pt(tg, dist)
            _, t = resample(rng, L.one_row(tg, 0, dist), 2_000_000, tg["pair"], dist, tg["which"], False)
            c = np.bincount(t.ravel(), minlength=10)[2:]
            ok = ex > 0
            assert c[~ok].sum() == 0
            ps.append(chisquare(c[ok], ex[ok] * c.sum())[1])
            print(f"   {dist:8s} {tg['pair']:18s} {L.name(tg):60s} largest abs difference of P(t) {np.abs(c / c.sum() - ex).max():.5f}, p = {ps[-1]:.3f}")
    ps = np.array(ps)
    print(f"   {len(ps)} p-values: smallest {ps.min():.4f}, {np.sum(ps < 0.01)} below 0.01, {np.sum(ps < 0.05)} below 0.05 (by chance {0.05 * len(ps):.1f})")


if __name__ == "__main__":
    main()
