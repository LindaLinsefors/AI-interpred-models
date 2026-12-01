"""Brute-force test of runner_subsets.resample that does not use the derivation.

For a target (a subset q of the four values, target numbers for them): natural states are kept if every value
of q is within a tolerance of its target AND the same exact equalities hold among the values of q as in the
target (same stratum).  The kept states are compared with
  (a) resample() called on a one-row dictionary that holds the target values only (everything else NaN), K = 400,000;
  (b) resample() called once (K = 1) on each kept state: natural states with q in a box, and fresh states drawn
      given the q of exactly those states, have the same distribution if resample is exact, at any tolerance.
Compared: mean and sd of y, the distribution of t, the shares of the three cases.

Run:  python -B v5_brute.py [millions of natural states, default 200] > v5_brute.txt
"""
import sys
import time

import numpy as np
from scipy.stats import chi2_contingency

from v5_lib import KEYS, known, natural, rs, values, y_final

N = int(sys.argv[1]) * 1_000_000 if len(sys.argv) > 1 else 200_000_000
CHUNK, K, CAP, SEED = 2_000_000, 400_000, 300_000, 2026
TOLS = {1: (0.02, 0.01, 0.005), 2: (0.06, 0.03, 0.015), 3: (0.1, 0.05, 0.025)}   # by number of distinct target values
SHARE = {1: 0.2, 2: 0.5, 3: 1.0}                                     # part of the natural states used
# (target values of q, one case of the stratum)
TARGETS = [
    (dict(Mp=1.0, Sp=0.3, M=1.8, S=1.0), 2),
    (dict(Mp=1.4, Sp=0.2, M=1.4, S=0.8), 1),
    (dict(Mp=1.0, Sp=0.3, S=1.0), 2), (dict(Mp=1.4, Sp=0.2, S=0.8), 1), (dict(Mp=1.2, Sp=0.5, S=0.5), 0),
    (dict(Mp=1.3, Sp=0.4, M=1.3), 0), (dict(Mp=0.9, Sp=0.3, M=1.6), 2), (dict(Mp=0.6, Sp=-0.4, M=0.6), 0),
    (dict(Sp=0.2, M=1.5, S=0.8), 1), (dict(Sp=-0.3, M=0.9, S=0.5), 1), (dict(Sp=0.6, M=1.4, S=0.6), 0),
    (dict(Mp=1.4, M=1.4, S=0.6), 0), (dict(Mp=0.8, M=0.8, S=0.1), 0), (dict(Mp=0.8, M=1.5, S=0.8), 2),
    (dict(Mp=1.2, Sp=0.5), 0),
    (dict(M=1.3, S=0.6), 0),
    (dict(Mp=1.2, M=1.2), 0), (dict(Mp=0.6, M=1.4), 2),
    (dict(Mp=1.3, S=0.5), 0), (dict(Mp=0.7, S=0.7), 2),
    (dict(Sp=0.3, M=1.2), 0), (dict(Sp=0.8, M=1.0), 0), (dict(Sp=-0.5, M=1.5), 0),
    (dict(Sp=0.2, S=0.9), 1), (dict(Sp=0.5, S=0.5), 0), (dict(Sp=-0.2, S=0.3), 1),
    (dict(Mp=1.0), 0), (dict(Sp=0.4), 0), (dict(M=1.2), 0), (dict(S=0.6), 0),
]


def in_box(v, q, tol):
    """States whose values of q are within tol of the target and show the same exact equalities."""
    keys = list(q)
    idx = np.flatnonzero(np.abs(v[keys[0]] - q[keys[0]]) < tol)
    for k in keys[1:]:
        idx = idx[np.abs(v[k][idx] - q[k]) < tol]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            idx = idx[(v[a][idx] == v[b][idx]) == (q[a] == q[b])]
    return idx


def one_row(q, case):
    """The state dictionary for resample(): the target values, what they determine in this stratum, NaN elsewhere."""
    kn = known(q, case)
    full = dict(q)
    for cl in ({"M", "Mp"}, {"S", "Sp"}) if case == 0 else ({"M", "Mp"}, {"S", "x"}) if case == 1 else ({"M", "x"}, {"S", "Mp"}):
        got = [full[k] for k in cl if k in full]
        for k in cl:
            full.setdefault(k, got[0] if got else np.nan)
    s = {k: np.array([full.get(k, np.nan) if k in kn else np.nan]) for k in KEYS + ("x",)}
    return dict(s, case=np.array([case]), t=np.array([2]))


def moments(y):
    n, m, var = len(y), y.mean(), y.var()
    return m, np.sqrt(var / n), np.sqrt(var), np.sqrt(max(((y - m) ** 4).mean() - var ** 2, 0) / n) / (2 * np.sqrt(var))


def p_table(a, b, size):
    """p-value of the chi-square test that the integer samples a and b have one distribution."""
    tab = np.array([np.bincount(a, minlength=size), np.bincount(b, minlength=size)])
    tab = tab[:, tab.sum(0) > 0]
    return chi2_contingency(tab)[1] if tab.shape[1] > 1 else np.nan


def shares(a, lo, hi):
    return " ".join(f"{p:.3f}" for p in np.bincount(a, minlength=hi)[lo:] / len(a))


def main():
    rng = np.random.default_rng(SEED)
    kept = [dict(X=[], **{k: [] for k in KEYS + ("x", "case", "t")}) for _ in TARGETS]
    used = [0] * len(TARGETS)
    t0 = time.time()
    for c in range(N // CHUNK):
        X, v = natural(rng, CHUNK)
        for j, (q, _) in enumerate(TARGETS):
            d = len(set(q.values()))
            if c < SHARE[d] * (N // CHUNK):
                idx = in_box(v, q, TOLS[d][0]); used[j] += CHUNK
                kept[j]["X"].append(X[idx])
                for k in KEYS + ("x", "case", "t"):
                    kept[j][k].append(v[k][idx])
    print(f"{N:,} natural states (iid N(0,1), t uniform on 2..9) drawn in {time.time() - t0:.0f} s; reviewer's own generator")
    print("z = (natural - resampled) / s.e. of the difference; p = chi-square test that the two samples have one distribution.")
    print(f"Columns (a): resample() on the target values alone, K = {K:,}.  Columns (b): resample() once on every kept state (at most {CAP:,}).")
    print("\n| fixed: target | cases among kept | tol | kept | natural: mean y | sd y | (a) mean y | (a) sd y | (a) z mean | (a) z sd | (a) p for t | (a) p for case "
          "| (b) z mean (paired) | (b) sd y | (b) z sd | (b) p for t | (b) p for case |")
    print("|" + "---|" * 17)
    details = []
    for j, (q, case) in enumerate(TARGETS):
        nat = {k: np.concatenate(a) for k, a in kept[j].items()}
        nat["y"] = y_final(nat["X"])
        fixed = tuple(k for k in KEYS if k in q)
        d = len(set(q.values()))
        Xa, ta = rs.resample(rng, one_row(q, case), K, fixed, "normal")
        a = values(Xa[0], ta[0]); a["y"] = y_final(Xa[0])
        ok = all(np.all(a[k] == q[k]) for k in fixed) and not np.isnan(a["y"]).any()
        ma, ea, sa, esa = moments(a["y"])
        label = ", ".join(f"{rs.NAME[k]} = {q[k]}" for k in fixed)
        for tol in TOLS[d]:
            g = np.all([np.abs(nat[k] - q[k]) < tol for k in fixed], 0)
            n = g.sum()
            if n < 30:
                print(f"| {label} | | {tol} | {n} | too few |" + " |" * 12); continue
            y, tn, cn = nat["y"][g], nat["t"][g], nat["case"][g]
            m, e, sd, esd = moments(y)
            # (b): one fresh state for each kept state (at most CAP of them)
            i = np.flatnonzero(g)[:CAP]
            Xb, tb = rs.resample(rng, {k: nat[k][i] for k in KEYS + ("x", "case", "t")}, 1, fixed, "normal")
            b = values(Xb[:, 0], tb[:, 0]); b["y"] = y_final(Xb[:, 0])
            assert all(np.array_equal(b[k], nat[k][i]) for k in fixed)
            dy = b["y"] - nat["y"][i]; mb, eb, sb, esb = moments(b["y"]); _, _, sn, esn = moments(nat["y"][i])
            print(f"| {label} | {' '.join(str(k) for k in np.unique(cn))} | {tol} | {n:,} | {m:.3f} ± {e:.3f} | {sd:.3f} ± {esd:.3f} "
                  f"| {ma:.3f} ± {ea:.3f} | {sa:.3f} ± {esa:.3f} | {(m - ma) / np.hypot(e, ea):+.1f} | {(sd - sa) / np.hypot(esd, esa):+.1f} "
                  f"| {p_table(tn, ta[0], 10):.3f} | {p_table(cn, a['case'], 3):.3f} "
                  f"| {dy.mean() / (dy.std() / np.sqrt(len(dy))):+.1f} | {sb:.3f} | {(sn - sb) / np.hypot(esn, esb):+.1f} "
                  f"| {p_table(nat['t'][i], b['t'], 10):.3f} | {p_table(nat['case'][i], b['case'], 3):.3f} |")
            if tol == TOLS[d][1]:
                details.append(f"{label} (tol {tol}, {n:,} kept; (a) fixed values exact and no NaN: {ok})\n"
                               f"    t = 2..9   natural: {shares(tn, 2, 10)}\n               (a):     {shares(ta[0], 2, 10)}\n"
                               f"               (b):     {shares(b['t'], 2, 10)}\n"
                               f"    cases 0 1 2  natural: {shares(cn, 0, 3)}   (a): {shares(a['case'], 0, 3)}   (b): {shares(b['case'], 0, 3)}")
    print("\nDistribution of t and shares of the cases (0 below, 1 new runner-up, 2 new maximum) at the middle tolerance:")
    print("\n".join(details))


if __name__ == "__main__":
    main()
