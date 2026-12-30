"""Shared by runner_mistakes_pairs.py and _triples.py: sequences in which the network names S or T, both old and positive.  Values relative to M; g = score against the newest place in input units."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

E = (U[:9] - U[9]) / 61.8


def run(X):
    h = np.zeros((len(X), 16))
    for t in range(10):
        h = np.maximum(X[:, t:t + 1] * w + h @ W.T, 0)
    return h


def data(seed, N=500_000):
    """X, order (places of the largest first), sorted values, final state, 'third named instead of the runner-up'."""
    X = sample(N, seed=seed)[:, :10]; od = np.argsort(-X, 1); srt = np.take_along_axis(X, od, 1)
    k = (srt[:, 1] > .1 * srt[:, 0]) & (od[:, 1] < 9) & (od[:, 2] < 9) & (srt[:, 2] > 0); X, od, srt = X[k] / srt[k, :1], od[k], srt[k] / srt[k, :1]
    h = run(X); a = (h @ U.T).argmax(1); k = (a == od[:, 1]) | (a == od[:, 2]); return X[k], od[k], srt[k], h[k], a[k] == od[k, 2]


def keep(X, od, ranks):
    Y = np.zeros_like(X); i = np.arange(len(X))
    for r in ranks:
        Y[i, od[:, r]] = X[i, od[:, r]]
    return Y


def val(h, q):
    return (h * E[q]).sum(1)
