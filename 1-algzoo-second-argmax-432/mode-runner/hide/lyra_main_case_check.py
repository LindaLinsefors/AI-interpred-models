"""Check the three meanings of the previous value, using the same samples as free_cells_main.py.

Run with python -B. Read only the trained weights, reconstruct the coordinate,
and index the two largest inputs directly. Also check the threshold crossings
in two illustrative sequences, varying just the time of the old maximum.
"""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[3]
with np.load(root / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz") as weights:
    w = weights["W_ih"][:, 0].astype(float)
    W = weights["W_hh"].astype(float)
    U = weights["W_out"].astype(float)

N = np.delete(np.arange(16), [4, 5, 9])
values, vectors = np.linalg.eig(W[np.ix_(N, N)].T)
runner = np.argmin(abs(values - 0.9735))
left = vectors[:, runner].real
left /= (left @ W[N, 4]) * w[4]
assert np.isclose(left @ W[N, 4], 1 / w[4])
comp = np.array([1, 6, 7, 8])
kappa = -left[np.searchsorted(N, comp)] * w[comp]


def forward(x):
    state = np.zeros((len(x), 16))
    for step in x.T:
        state = np.maximum(state @ W.T + step[:, None] * w, 0)
    return state


def collect(seed):
    # Sufficient statistics per pair of ages, including target and constant.
    stats = np.zeros((10, 10, 6, 6))
    for sub in np.random.SeedSequence(seed).spawn(8):
        rng = np.random.default_rng(sub)
        t = rng.integers(2, 10, 1_000_000)
        x = rng.standard_normal((len(t), 10))
        cols = np.arange(10)
        x[cols < 9 - t[:, None]] = -np.inf
        i, j = x.argsort(axis=1)[:, -2:].T
        keep = (np.maximum(i, j) < 8) & (x[np.arange(len(x)), i] > 0)
        x, i, j = x[keep], i[keep], j[keep]
        before = np.where(cols < np.maximum(i, j)[:, None], x, -np.inf)
        prev = np.partition(before, -2, axis=1)[:, -2]
        prev[~np.isfinite(prev)] = 0
        x[~np.isfinite(x)] = 0
        y = forward(x)[:, N] @ left
        rows = np.arange(len(x))
        data = np.column_stack((x[rows, j], x[rows, i], prev.clip(min=0),
                                prev.clip(max=0), y, np.ones(len(x))))
        cell = (9 - j) * 10 + 9 - i
        for c in np.unique(cell):
            d = data[cell == c]
            stats[divmod(c, 10)] += d.T @ d
    return stats


def compare(train, test):
    M, S, pos, neg, target, one = np.eye(6)
    for name, extra in [("two values", []), ("positive", [pos]),
                        ("raw", [pos + neg]), ("split", [pos, neg])]:
        design = np.stack([M, S, *extra])
        residual = np.zeros((10, 10))
        for i, j in zip(*np.nonzero(train[:, :, 5, 5])):
            gram = train[i, j]
            b = np.linalg.lstsq(design @ gram @ design.T, design @ gram @ target, rcond=None)[0]
            err = target - b @ design
            residual[i, j] = err @ test[i, j] @ err
        i, j = np.indices((10, 10))
        for mask in [i != j, i > j, i < j]:
            g = test[mask].sum(axis=0)
            total = target @ g @ target - (target @ g @ one)**2 / (one @ g @ one)
            print(f"{name:12s} {int(one @ g @ one):9d} {residual[mask].sum()/total:.5%}")


def example(gap):
    x = np.zeros(9)
    x[[6-gap, 1, 6]] = [1, 0.4, 1.6]
    state = forward(x[None, :])[0]
    # Scan for all changes of winner up to the midpoint between S and M.
    grid = np.linspace(-0.2, 1.3, 15001)
    scores = np.maximum(W @ state + grid[:, None] * w, 0) @ U.T
    new = scores.argmax(axis=1) == 9
    assert not new[0] and new[-1] and np.sum(new[1:] != new[:-1]) == 1
    share = {2: 0.97, 6: 0.04}[gap]
    estimate = 0.9735**2 * (2.09 * 1.6 + 6.93 * (0.4 + 0.6 * share))
    print("gap, predicted, actual, first winning grid value:", gap, estimate,
          state[N] @ left, grid[new][0])


if __name__ == "__main__":
    print("eigenvalue, direct input, kappa:", values[runner].real, left @ w[N], kappa)
    for gap in [2, 6]:
        example(gap)
    print("All / new runner-up / overtaking. Test counts and MSE / Var.")
    compare(collect(51), collect(52))
