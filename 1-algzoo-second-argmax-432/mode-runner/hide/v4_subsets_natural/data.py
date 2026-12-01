"""States (sequence, t), t = 2..9, of M_16,10 on iid N(0,1) inputs: the runner coordinate y and
the four values Mp = M_{t-1}, Sp = S_{t-1}, M = M_t, S = S_t.  Own implementation; run with python -B.
`python -B data.py` runs the self-checks."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "m16_10_weights.npz"                  # exists only in the Modal container (a copy made by the image)
if not WEIGHTS.exists():                               # locally: the colleague's read-only folder
    WEIGHTS = HERE.parents[3] / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz"
Z = np.load(WEIGHTS)
w = Z["W_ih"].astype(np.float64)[:, 0]                 # (16,)
W = Z["W_hh"].astype(np.float64)                       # (16, 16)
O = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]      # all neurons except 4, 5, 9
A = W[np.ix_(O, O)]
lam, V = np.linalg.eig(A)
K = int(np.argmin(np.abs(lam - 0.9735)))               # the real eigenvalue 0.9735
LAM = lam[K].real
l = np.linalg.inv(V)[K]
l = np.real(l / (l @ W[O, 4]))                         # gauge: l @ W[o, 4] = 1
LY = np.zeros(16)
LY[O] = l / w[4]                                       # y = LY @ h_t

NAMES = ["Mp", "Sp", "M", "S"]                         # M_{t-1}, S_{t-1}, M_t, S_t
STEPS = np.arange(2, 10)


def simulate(n, seed, one_step=False, chunk=250_000):
    """n sequences -> y (n, 8) and vals (n, 8, 4) for t = 2..9 (columns Mp, Sp, M, S).
    one_step=True keeps one uniformly chosen step per sequence: y (n,), vals (n, 4)."""
    rng = np.random.default_rng(seed)
    ys, vs = [], []
    for a in range(0, n, chunk):
        x = rng.standard_normal((min(chunk, n - a), 10))
        h = np.zeros((len(x), 16))
        M = np.full(len(x), -np.inf)
        S = np.full(len(x), -np.inf)
        y = np.empty((len(x), 8))
        v = np.empty((len(x), 8, 4))
        for t in range(10):
            h = np.maximum(np.outer(x[:, t], w) + h @ W.T, 0.0)
            Mp, Sp = M, S
            S = np.maximum(Sp, np.minimum(Mp, x[:, t]))    # second largest of x_0..x_t
            M = np.maximum(Mp, x[:, t])                    # largest of x_0..x_t
            if t >= 2:
                y[:, t - 2] = h @ LY
                v[:, t - 2] = np.stack([Mp, Sp, M, S], 1)
        if one_step:
            i, k = np.arange(len(x)), rng.integers(0, 8, len(x))
            y, v = y[i, k], v[i, k]
        ys.append(y)
        vs.append(v)
    return np.concatenate(ys), np.concatenate(vs)


if __name__ == "__main__":
    print(f"eigenvalue {lam[K]:.6f}  (imag {lam[K].imag:.1e}),  w[4] = {w[4]:.4f},  l @ W[o,4] = {l @ W[O, 4]:.12f}")
    order = np.sort(np.abs(lam))[::-1]
    print("moduli of the eigenvalues of A, descending:", np.round(order, 4))
    # check 1: l is a left eigenvector
    print("max |l A - lam l| =", np.abs(l @ A - LAM * l).max())
    # check 2: against modes.py of the mechanistic report (read only)
    sys.path.insert(0, str(HERE.parents[2] / "mechanistic-report/hide"))
    import modes
    print("max |l - Re LEFT['runner']| =", np.abs(l - np.real(modes.LEFT["runner"])).max())
    # check 3: brute-force order statistics and a plain loop for the states
    rng = np.random.default_rng(5)
    x = rng.standard_normal((2000, 10))
    y, v = simulate(2000, 5)                               # same generator state as x above
    err_v = err_y = 0.0
    for t in STEPS:
        s_now, s_prev = np.sort(x[:, :t + 1], 1), np.sort(x[:, :t], 1)
        ref = np.stack([s_prev[:, -1], s_prev[:, -2], s_now[:, -1], s_now[:, -2]], 1)
        err_v = max(err_v, np.abs(ref - v[:, t - 2]).max())
        for n in range(50):
            h = np.zeros(16)
            for s in range(t + 1):
                h = np.maximum(w * x[n, s] + W @ h, 0)
            err_y = max(err_y, abs(h[O] @ l / w[4] - y[n, t - 2]))
    print("max error of the four values vs sorting:", err_v, "  max error of y vs plain loop:", err_y)
    # check 4: zero-prefix identity, h_t(x_0..x_t) = h_9(0,..,0,x_0..x_t)
    t = 5
    xz = np.concatenate([np.zeros((2000, 9 - t)), x[:, :t + 1]], 1)
    h = np.zeros((2000, 16))
    for s in range(10):
        h = np.maximum(np.outer(xz[:, s], w) + h @ W.T, 0)
    print("zero-prefix identity, max error at t = 5:", np.abs(h @ LY - y[:, t - 2]).max())
    # population numbers
    y, v = simulate(2_000_000, 1)
    Mp, Sp, M, S = np.moveaxis(v, 2, 0)
    print(f"Var(y) over the population (2M sequences x 8 steps) = {y.var():.4f},  mean = {y.mean():.4f}")
    print("Var(y) per step t = 2..9:", np.round(y.var(0), 3))
    newmax, below = S == Mp, S == Sp
    newrun = ~newmax & ~below
    print(f"cases: new maximum {newmax.mean():.4f}  new runner-up {newrun.mean():.4f}  below {below.mean():.4f}"
          f"   (exact: {np.mean(1 / (STEPS + 1)):.4f}, {np.mean(1 / (STEPS + 1)):.4f}, {np.mean((STEPS - 1) / (STEPS + 1)):.4f})")
    assert ((M == Mp) == ~newmax).all() and (newrun <= (M == Mp)).all()
    yy = y.ravel()
    Vcase = sum(m.mean() * yy[m.ravel()].var() for m in (newmax, newrun, below))
    print(f"mean variance within the three cases = {Vcase:.4f}")
