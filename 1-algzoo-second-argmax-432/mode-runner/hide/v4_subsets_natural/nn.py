"""Nearest-neighbour estimate of V(q) = E[Var(y | q)] from naturally sampled states, one per sequence.

A stratum is the set of states with the same pattern of exact equalities among the values of q.
Within a stratum the values of q that are not copies of another one are continuous coordinates.
For each state i, j(i) is its nearest neighbour (Euclidean, same stratum, another sequence), and

    mean_i (y_i - y_j(i))^2 / 2  =  V(q)  +  mean_i (m(q_i) - m(q_j(i)))^2 / 2  (+ noise),   m(q) = E[y | q],

so the estimate is biased upward by a term that goes to zero like n^(-2/d) (d = number of coordinates).
Levels: the n states are cut into 1, 2, 4, ... disjoint blocks, each block is treated as its own
sample, and the block results are averaged; so every level uses all states, and only the bias changes.

  python -B nn.py     local check of the code on a synthetic y with known answer (about a minute)
"""
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.spatial import cKDTree
from data import NAMES, simulate

EQUAL = [("S", "Sp"), ("M", "Mp"), ("S", "Mp")]           # the equalities that can hold
LEVELS = (1, 2, 4, 8, 16, 32)                              # numbers of blocks
N, SEED = 8_000_000, 21                                    # the sample of the main run


def sample():
    """The main sample: y (N,), vals (N, 4), one state per sequence."""
    return simulate(N, SEED, one_step=True)


def strata(vals, q):
    """Stratum label of each state (bit k set when the k-th equality of EQUAL holds; both values must be in q)."""
    code = np.zeros(len(vals), int)
    for k, (a, b) in enumerate(EQUAL):
        if a in q and b in q:
            code += (vals[:, NAMES.index(a)] == vals[:, NAMES.index(b)]) << k
    return code


def nn_terms(y, vals, q, workers=-1):
    """(y_i - y_j)^2 / 2 with j the nearest neighbour of i in its stratum; also the stratum's dimension."""
    Z, code = vals[:, [NAMES.index(n) for n in q]], strata(vals, q)
    terms, dim = np.empty(len(y)), np.empty(len(y), int)
    for s in np.unique(code):
        m = np.flatnonzero(code == s)
        Zs = Z[m]
        free = [k for k in range(len(q)) if not any((Zs[:, k] == Zs[:, j]).all() for j in range(k))]
        d, j = cKDTree(Zs[:, free]).query(Zs[:, free], k=2, workers=workers)
        assert (j[:, 0] == np.arange(len(m))).all() and (d[:, 1] > 0).all()
        terms[m] = (y[m] - y[m[j[:, 1]]]) ** 2 / 2
        dim[m] = len(free)
    return terms, code, dim


def estimate(y, vals, q, levels=LEVELS, workers=-1):
    """Per level: (states per block, estimate, standard error over blocks or nan, {stratum: (share, mean, dim)},
    block means)."""
    out = []
    for nb in levels:
        n = len(y) // nb
        terms, code, dim = map(np.concatenate, zip(*[nn_terms(y[b * n:(b + 1) * n], vals[b * n:(b + 1) * n], q, workers)
                                                      for b in range(nb)]))
        blocks = terms[:nb * n].reshape(nb, n).mean(1)
        se = blocks.std(ddof=1) / np.sqrt(nb) if nb >= 8 else np.nan
        per = {int(s): (np.mean(code == s), terms[code == s].mean(), int(dim[code == s][0])) for s in np.unique(code)}
        out.append((n, terms.mean(), se, per, blocks))
    return out


def extrapolate(lv_a, lv_b):
    """Richardson step from two levels with block sizes n and n/2, per stratum, bias ~ n^(-2/d)."""
    tot = 0.0
    for s, (share, mean_a, d) in lv_a[3].items():
        r = 2 ** (2 / d)
        tot += share * (r * mean_a - lv_b[3][s][1]) / (r - 1)
    return tot


if __name__ == "__main__":
    # synthetic check: y = g(q) + sigma(q) * noise, so that V(q) = E[sigma(q)^2] is known exactly
    n = 1_000_000
    _, vals = simulate(n, 3, one_step=True)
    eps = np.random.default_rng(4).standard_normal(n)
    print(f"synthetic check, {n} states (one per sequence): y = g(q) + sigma(q) * noise")
    print(f"{'subset':12s}{'true V':>9s}" + "".join(f"{'n=' + str(n // nb):>11s}" for nb in LEVELS) + f"{'se':>8s}{'extrap.':>9s}")
    for q in (["S"], ["Mp", "S"], ["Mp", "Sp", "S"], ["Sp", "M", "S"], NAMES):
        Z = vals[:, [NAMES.index(a) for a in q]]
        code = strata(vals, q)
        g = 4 * Z.sum(1) + 5 * np.maximum(Z[:, -1], 0) + 3 * code     # mean: slopes like those of y, jumps between strata
        sig = 0.6 + 0.5 * np.abs(Z[:, 0]) + 0.3 * (code > 0)
        lv = estimate(g + sig * eps, vals, q)
        print(f"{'+'.join(q):12s}{np.mean(sig ** 2):9.4f}" + "".join(f"{l[1]:11.4f}" for l in lv)
              + f"{lv[3][2]:8.4f}{extrapolate(lv[0], lv[1]):9.4f}")
