"""V7. A check of claim 1 that uses no sampler at all: group natural quiet states by (t, a_M, a_S) and, within a group,
by 20 quantile bins of S/M; the share of variance of the tape coordinates / M left within groups estimates
FU(ages only) and (slightly from above, because a bin has a width) FU(V0).
Population: quiet states at steps 3..9 of 300,000 N(0,1) sequences (seed 71).  Also on M_t > 0.5.
Run:  python -B v7_groupby.py > v7_groupby.txt"""
from vb import *

P = Pop(300_000, seed=71)
c = P.f["cT"]
print(f"{P.n} quiet states from 300000 sequences (seed 71)")


def within(c, g):
    """Mean within-group variance (unbiased, groups of size >= 2), summed over coordinates / total variance."""
    order = np.argsort(g, kind="stable")
    gs, cs = g[order], c[order]
    start = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    n = np.diff(np.r_[start, len(gs)])
    s1, s2 = np.add.reduceat(cs, start), np.add.reduceat(cs ** 2, start)
    ok = n >= 2
    ss = (s2 - s1 ** 2 / n[:, None])[ok].sum(0)                           # within sum of squares
    return (ss / (n[ok] - 1).sum()).sum() / c.var(0).sum(), len(n), int(np.median(n))


for label, q in (("all quiet states", np.ones(P.n, bool)), ("M_t > 0.5", P.M > 0.5)):
    g_age = (P.t * 100 + P.aM * 10 + P.aS)[q]
    r = (P.S / P.M)[q]
    rank = np.empty(q.sum())
    for g in np.unique(g_age):                                            # quantile bin of S/M within the age group
        m = g_age == g
        rank[m] = np.floor(20 * np.argsort(np.argsort(r[m])) / m.sum())
    f1, n1, m1 = within(c[q], g_age)
    f2, n2, m2 = within(c[q], g_age * 100 + rank.astype(int))
    f0, _, _ = within(c[q], P.t[q])
    print(f"{label:18s}: step only FU {f0:.3f};  (t, a_M, a_S): FU {f1:.3f} ({n1} groups, median size {m1});  + 20 bins of S/M: FU {f2:.3f} ({n2} groups, median size {m2})")
