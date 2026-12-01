"""Naturally sampled states of M_16,10, their runner coordinate, and the nearest-neighbour search. Shared by all scripts here.

    h_t = ReLU(w x_t + W h_{t-1}),  h_{-1} = 0
    y   = l @ h_t[o] / w[4]        l = left eigenvector of A = W[o, o] for the eigenvalue 0.9735, l @ W[o, 4] = 1

A state is (sequence, t): x_0..x_9 iid N(0,1), and ONE step t per sequence, uniform on 2..9, so that no two states
share a sequence.   G4 = (M_{t-1}, S_{t-1}, M_t, S_t), with M >= S the two largest of the prefix.

Run with `python -B states.py` for the self-checks (they only read the colleague's folder and mechanistic-report/hide).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CASE_STUDY = HERE.parents[2]                                    # 1-algzoo-second-argmax-432/
_d = np.load(CASE_STUDY.parent / "reverse-engineered-networks" / CASE_STUDY.name / "code" / "m16_10_weights.npz")
w, W = _d["W_ih"][:, 0].astype(np.float64), _d["W_hh"].astype(np.float64)

o = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]               # all neurons except 4, 5, 9
lam, V = np.linalg.eig(W[np.ix_(o, o)])
K = int(np.argmin(np.abs(lam - 0.9735)))                        # the runner eigenvalue
l = np.linalg.inv(V)[K]
l = l / (l @ W[o, 4])                                           # gauge: l @ W[o, 4] = 1
assert abs(lam[K] - 0.9735) < 1e-4 and lam[K].imag == 0 and np.abs(l.imag).max() < 1e-12   # a real mode
assert np.sum(np.abs(lam) > abs(lam[K])) == 1                   # second largest in modulus
l = l.real
READ = np.zeros(16)
READ[o] = l / w[4]                                              # y = h_t @ READ

CASES = ["below", "new maximum", "new runner-up"]               # case 0, 1, 2
FREE = [[2, 3], [0, 1, 2], [2, 1, 3]]                           # free coordinates of G4 in each case (columns of G4)
STEPS = np.arange(10)


def top2(x, last):
    """(largest, second largest) of x_0..x_last, per row."""
    return np.sort(np.where(STEPS <= last[:, None], x, -np.inf), axis=1)[:, :-3:-1]


def y_and_g4(x, t):
    """Runner coordinate y of the state h_t, and G4 = (M_{t-1}, S_{t-1}, M_t, S_t), for sequences x (n, 10), steps t (n,)."""
    h, y = np.zeros((len(x), 16)), np.empty(len(x))
    for s in range(10):
        h = np.maximum(x[:, [s]] * w + h @ W.T, 0.0)
        y[t == s] = h[t == s] @ READ
    return y, np.hstack([top2(x, t - 1), top2(x, t)])


def sample_states(n, seed, chunk=500_000):
    """n independent states. Returns t (n,), G4 (n, 4), y (n,)."""
    rng = np.random.default_rng(seed)
    t, G4, y = np.empty(n, np.int8), np.empty((n, 4)), np.empty(n)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        x = rng.standard_normal((b - a, 10))
        t[a:b] = rng.integers(2, 10, b - a)
        y[a:b], G4[a:b] = y_and_g4(x, t[a:b])
    return t, G4, y


def case_of(G4):
    """0 = below (x_t < S_{t-1}), 1 = new maximum (x_t > M_{t-1}), 2 = new runner-up (in between)."""
    return np.where(G4[:, 2] > G4[:, 0], 1, np.where(G4[:, 3] > G4[:, 1], 2, 0)).astype(np.int8)


def nearest(X):
    """For each row of X: index of the nearest other row, and the distance to it."""
    dist, j = cKDTree(X).query(X, k=2, workers=-1)
    assert (dist[:, 1] > 0).all()                               # no duplicate points, so j[:, 0] is the row itself
    return j[:, 1], dist[:, 1]


def neighbours(G4, case, t, n_blocks, scale=lambda X, c: X):
    """Nearest neighbour of every state inside its block (n_blocks consecutive blocks), under three conditions:
    'G4':    same case, nearest in the free coordinates of G4
    'G4,t':  same case and same step t, nearest in the free coordinates
    'Mt,St': any case and step, nearest in (M_t, S_t)
    Returns the neighbour indices and, for 'G4', the distances. scale(X, case) may rescale the coordinates first."""
    n = len(t)
    j = {k: np.empty(n, np.int32) for k in ("G4", "G4,t", "Mt,St")}
    dist = np.empty(n)
    for blk in np.split(np.arange(n, dtype=np.int32), n_blocks):
        j["Mt,St"][blk] = blk[nearest(scale(G4[blk][:, [2, 3]], None))[0]]
        for c in range(3):
            i = blk[case[blk] == c]
            X = scale(G4[i][:, FREE[c]], c)
            jj, dist[i] = nearest(X)
            j["G4"][i] = i[jj]
            for s in range(2, 10):
                k = i[t[i] == s]
                j["G4,t"][k] = k[nearest(X[t[i] == s])[0]]
    return j, dist


def group_means(e, mask):
    """Mean of e over the states of the mask, inside each of 64 consecutive groups of states."""
    return (e * mask).reshape(64, -1).sum(1) / mask.reshape(64, -1).sum(1)


def mean_se(z):
    return z.mean(), z.std(ddof=1) / np.sqrt(len(z))


if __name__ == "__main__":
    print(f"runner eigenvalue {lam[K].real:.6f};  |eigenvalues| sorted: {np.round(np.sort(np.abs(lam))[::-1], 4)}")
    print(f"w[4] = {w[4]:.4f};  l @ W[o, 4] = {l @ W[o, 4]:.12f};  l @ A - lam l: max |.| = "
          f"{np.abs(l @ W[np.ix_(o, o)] - lam[K].real * l).max():.2e}")
    print("l =", np.round(l, 5))

    # 1. same l and same states as the mechanistic report's code
    sys.path.insert(0, str(CASE_STUDY / "mechanistic-report" / "hide"))
    import modes
    assert np.abs(modes.LEFT["runner"].imag).max() < 1e-12
    print(f"max |l - real(LEFT['runner'])| = {np.abs(l - modes.LEFT['runner'].real).max():.2e}")
    assert np.allclose(l, modes.LEFT["runner"].real, rtol=0, atol=1e-12)

    rng = np.random.default_rng(0)
    x, t = rng.standard_normal((20_000, 10)), rng.integers(2, 10, 20_000)
    y, G4 = y_and_g4(x, t)
    H = modes.run(x)                                            # (n, 10, 16), the report's forward pass
    y_ref = modes.coords(H)["runner"][np.arange(len(x)), t] / modes.w[4]
    print(f"max |y - y from modes.coords| = {np.abs(y - y_ref).max():.2e}")
    assert np.allclose(y, y_ref, rtol=0, atol=1e-10)

    # 2. G4 and the case against a plain loop over sequences
    c = case_of(G4)
    for i in range(2000):
        prev, xt = np.sort(x[i, :t[i]])[::-1], x[i, t[i]]
        now = np.sort(x[i, :t[i] + 1])[::-1]
        assert (G4[i] == [prev[0], prev[1], now[0], now[1]]).all()
        assert c[i] == (1 if xt > prev[0] else 2 if xt > prev[1] else 0)
    # in each case the columns outside FREE are copies of free ones
    assert (G4[c == 0][:, [0, 1]] == G4[c == 0][:, [2, 3]]).all()          # below: nothing changes
    assert (G4[c == 1][:, 3] == G4[c == 1][:, 0]).all()                    # new maximum: S_t = M_{t-1}
    assert (G4[c == 2][:, 0] == G4[c == 2][:, 2]).all()                    # new runner-up: M_t = M_{t-1}
    print("G4, case and the forward pass agree with the reference code: OK")

    # 3. case shares against the exact values  P(new max | t) = P(new runner-up | t) = 1 / (t + 1)
    t, G4, y = sample_states(2_000_000, 1)
    c = case_of(G4)
    exact = np.mean(1 / (np.arange(2, 10) + 1))
    print("shares below / new max / new runner-up: " + " ".join(f"{s:.5f}" for s in np.bincount(c) / len(c))
          + f"   exact: {1 - 2 * exact:.5f} {exact:.5f} {exact:.5f}"
          + f"   (se {np.sqrt(.64 * .36 / len(c)):.5f}, {np.sqrt(.18 * .82 / len(c)):.5f}, {np.sqrt(.18 * .82 / len(c)):.5f})")
    print("share of each t: " + " ".join(f"{s:.4f}" for s in np.bincount(t)[2:] / len(t)) + "  (exact 0.1250)")
    print(f"mean y = {y.mean():.4f}, var y = {y.var():.4f}; R^2 of the report's law 1.9 M_t + 5.5 max(S_t, 0): "
          f"{1 - np.mean((y - 1.9 * G4[:, 2] - 5.5 * np.maximum(G4[:, 3], 0)) ** 2) / y.var():.4f}")
