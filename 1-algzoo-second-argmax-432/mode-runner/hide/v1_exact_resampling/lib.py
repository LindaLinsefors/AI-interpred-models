"""Exact conditional resampling of states of the second-argmax RNN, for the runner coordinate.

Network     h_t = ReLU(w x_t + W h_{t-1}), h_{-1} = 0, t = 0..9, no biases.
Coordinate  y = l @ h_t[o] / w[4];  l = left eigenvector of A = W[o, o] for the eigenvalue 0.9735, with l @ W[o, 4] = 1.
Population  x_0..x_9 iid N(0,1); a state is (sequence, t) with t uniform on 2..9.
G4          (M_{t-1}, S_{t-1}, M_t, S_t): the largest and second largest of x_0..x_{t-1} and of x_0..x_t.

Conditional distribution of a state given G4 (phi, Phi = density and distribution function of N(0,1);
m' = M_{t-1}, s' = S_{t-1}):
  density of (t, m', s')  =  (1/8) t (t-1) phi(m') phi(s') Phi(s')^(t-2)        [x_0..x_{t-1} are t iid inputs]
  times the factor of x_t:   phi(M_t) (new maximum),  phi(S_t) (new runner-up),  Phi(s') (below: only x_t < s' is known)
  =>  P(t | G4) is proportional to  t (t-1) Phi(s')^(t-2)  in all three cases.
  Given G4 and t: (position of m', position of s') is uniform over the t (t-1) ordered pairs of distinct positions
  in 0..t-1; the other t-2 inputs before x_t are iid N(0,1) conditioned on < s'; x_t = M_t (new maximum), S_t (new
  runner-up) or N(0,1) conditioned on < s' (below); all of these are independent.
Given only (M_t, S_t) = (m, s): density of (t, m, s) = (1/8) (t+1) t phi(m) phi(s) Phi(s)^(t-1), so
  P(t | m, s) is proportional to (t+1) t Phi(s)^(t-2); positions uniform over the ordered pairs in 0..t; the other
  t-1 inputs are iid N(0,1) conditioned on < s.

States are stored right-aligned: x_0..x_t in the last t+1 of 10 columns, zeros in front (zero inputs leave the zero
state at zero, so the last state of such a row is h_t; runner_given_G4.py checks this).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
CASE_STUDY = HERE.parents[2]
WEIGHTS = CASE_STUDY.parent / "reverse-engineered-networks" / CASE_STUDY.name / "code" / "m16_10_weights.npz"
STEPS = np.arange(2, 10)
COLS = np.arange(10)
CASES = ["below", "new runner-up", "new maximum"]           # case 0, 1, 2

# ---------------------------------------------------------------- network and runner coordinate
_d = np.load(WEIGHTS)
w, W = _d["W_ih"][:, 0].astype(np.float64), _d["W_hh"].astype(np.float64)
o = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]
A = W[np.ix_(o, o)]
lam, V = np.linalg.eig(A)
k_run = np.argsort(-np.abs(lam))[1]                         # second largest eigenvalue in modulus
assert abs(lam[k_run].imag) < 1e-12 and abs(lam[k_run].real - 0.9735) < 1e-3
l = np.linalg.inv(V)[k_run]
l = np.real(l / (l @ W[o, 4]))
READ = np.zeros(16)
READ[o] = l / w[4]                                          # y = h @ READ


def last_state(x):
    """State after the last column of x (n, steps), starting from the zero state."""
    h = np.zeros((len(x), 16))
    for j in range(x.shape[1]):
        h = np.maximum(x[:, j, None] * w + h @ W.T, 0.0)
    return h


# ---------------------------------------------------------------- states and their description
def natural(rng, n):
    """n states of the population, right-aligned."""
    t = rng.integers(2, 10, n)
    x = rng.standard_normal((n, 10))
    x[COLS < (9 - t)[:, None]] = 0.0
    return x, t


def top(x, live, k):
    """The k largest live entries of each row (descending) and their columns."""
    z = np.where(live, x, -np.inf)
    rows, vals, cols = np.arange(len(z)), [], []
    for _ in range(k):
        i = z.argmax(1)
        vals.append(z[rows, i])
        cols.append(i)
        z[rows, i] = -np.inf
    return vals, cols


def describe(x, t):
    """Everything used about right-aligned states x (n, 10) at steps t. Ages count back from x_t (column 9)."""
    live = COLS >= (9 - t)[:, None]
    (M, S, T), (iM, iS, _) = top(x, live, 3)
    (Mp, Sp), (iMp, iSp) = top(x, live & (COLS < 9), 2)
    case = np.where(M > Mp, 2, np.where(S > Sp, 1, 0))      # G4 alone fixes the case
    return dict(t=t, y=last_state(x) @ READ, Mp=Mp, Sp=Sp, M=M, S=S, T=T, aM=9 - iM, aS=9 - iS,
                aMp=9 - iMp, aSp=9 - iSp, xbar=x.sum(1) / (t + 1), case=case)


def chunks(n, size):
    return [slice(a, min(a + size, n)) for a in range(0, n, size)]


def population(rng, n):
    """Descriptions of n natural states."""
    parts = [describe(*natural(rng, s.stop - s.start)) for s in chunks(n, 500_000)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------- exact conditional samplers
def p_step(base, ceil):
    """P(t) for t = 2..9 per row, proportional to base(t) * Phi(ceil)^(t-2)."""
    p = base * ndtr(ceil)[:, None] ** (STEPS - 2)
    return p / p.sum(1, keepdims=True)


def draw_t(rng, base, ceil):
    cdf = np.cumsum(p_step(base, ceil), axis=1)
    return 2 + ((1.0 - rng.random(len(ceil)))[:, None] * cdf[:, -1:] > cdf).sum(1)


def build(rng, t, ceil, hi, lo, window, last=None, cols=None):
    """Right-aligned states: hi and lo on a uniformly random ordered pair of distinct positions among
    x_0..x_{window-1} (or in the given columns), every other input N(0,1) conditioned on < ceil, and
    x_t = last where last is not NaN."""
    n = len(t)
    x = ndtri((1.0 - rng.random((n, 10))) * ndtr(ceil)[:, None])
    x[COLS < (9 - t)[:, None]] = 0.0
    if last is not None:
        x[:, 9] = np.where(np.isnan(last), x[:, 9], last)
    if cols is None:
        p_hi = rng.integers(0, window)
        p_lo = (p_hi + 1 + rng.integers(0, window - 1)) % window
        cols = 9 - t + p_hi, 9 - t + p_lo
    rows = np.arange(n)
    x[rows, cols[0]], x[rows, cols[1]] = hi, lo
    return x


def given_G4(rng, g, t=None, cols=None):
    """Fresh states with the G4 of g; the step and the columns of M_{t-1}, S_{t-1} are drawn unless given."""
    if t is None:
        t = draw_t(rng, STEPS * (STEPS - 1), g["Sp"])
    last = np.where(g["case"] == 2, g["M"], np.where(g["case"] == 1, g["S"], np.nan))
    return build(rng, t, g["Sp"], g["Mp"], g["Sp"], t, last, cols), t


def given_MS(rng, g):
    """Fresh states with the (M_t, S_t) of g."""
    t = draw_t(rng, STEPS * (STEPS + 1), g["S"])
    return build(rng, t, g["S"], g["M"], g["S"], t + 1), t


G4_KEYS = ["Mp", "Sp", "M", "S"]
SAMPLERS = {            # condition -> (sampler, what the fresh states must reproduce exactly)
    "G4": (given_G4, G4_KEYS),
    "G4, t": (lambda rng, g: given_G4(rng, g, g["t"]), G4_KEYS + ["t"]),
    "(M_t, S_t)": (given_MS, ["M", "S"]),
    "G4, t, positions": (lambda rng, g: given_G4(rng, g, g["t"], (9 - g["aMp"], 9 - g["aSp"])),
                         G4_KEYS + ["t", "aMp", "aSp"]),    # an extra: only the other inputs are redrawn
}

# quantities that the conditions do not fix, used to compare fresh states with natural ones
FEATS = ([("y", lambda D: D["y"]), ("y^2", lambda D: D["y"] ** 2), ("t", lambda D: D["t"]),
          ("age of maximum", lambda D: D["aM"]), ("age of runner-up", lambda D: D["aS"]),
          ("third largest of x_0..x_t", lambda D: D["T"]), ("mean of x_0..x_t", lambda D: D["xbar"])]
         + [(f"share of t = {k}", lambda D, k=k: D["t"] == k) for k in STEPS]
         + [(f"mean of y * [t = {k}]", lambda D, k=k: D["y"] * (D["t"] == k)) for k in STEPS]
         + [(f"share of age of maximum = {a}", lambda D, a=a: D["aM"] == a) for a in range(10)])


def feats(D, K=1):
    """FEATS of the states in D, averaged over consecutive blocks of K states."""
    return np.stack([np.asarray(f(D), float).reshape(-1, K).mean(1) for _, f in FEATS], 1).astype(np.float32)


def resample(rng, name, src, K, with_feats=True):
    """K fresh states for every source state, from the conditional distribution given `name`.
    Returns y (groups, K) and the group means of FEATS (groups, len(FEATS))."""
    sampler, fixed = SAMPLERS[name]
    ys, fs = [], []
    for s in chunks(len(src["t"]), max(1, 400_000 // K)):
        g = {k: np.repeat(src[k][s], K) for k in G4_KEYS + ["t", "case", "aMp", "aSp"]}
        D = describe(*sampler(rng, g))
        assert all(np.array_equal(D[k], g[k]) for k in fixed), "a fresh state lost its conditioning values"
        ys.append(D["y"].reshape(-1, K))
        fs.append(feats(D, K) if with_feats else np.zeros((len(ys[-1]), 0)))
    return np.concatenate(ys), np.concatenate(fs)


# ---------------------------------------------------------------- small statistics helpers
def mean_se(a):
    a = np.asarray(a, float)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))


def var_se(a):
    """Variance of iid values and its standard error."""
    d2 = (a - a.mean()) ** 2
    return d2.sum() / (len(a) - 1), d2.std(ddof=1) / np.sqrt(len(a))


def pm(v, se, digits=5):
    return f"{v:.{digits}g} +- {se:.2g}"


def ratio(v, se, v0, se0):
    """v / v0 with its standard error (independent estimates)."""
    r = v / v0
    return pm(r, abs(r) * np.hypot(se / v, se0 / v0))


def median_se(a):
    """Median and its standard error from the order statistics at 1/2 -+ 1/(2 sqrt(n))."""
    lo, med, hi = np.quantile(a, [0.5 - 0.5 / np.sqrt(len(a)), 0.5, 0.5 + 0.5 / np.sqrt(len(a))])
    return med, (hi - lo) / 2


def z_by_decile(v, dd):
    """z of the mean of dd within each decile of v."""
    b = np.searchsorted(np.quantile(v, np.arange(1, 10) / 10), v)
    return " ".join(f"{m / s:6.2f}" for m, s in (mean_se(dd[b == i]) for i in range(10)))
