"""E[Var(y | q)] for the runner coordinate y, by exact conditional resampling.

Pairs (one maximum, one runner-up):
  A (M_t, S_t)   B (M_t, S_{t-1})   C (M_{t-1}, S_t)   D (M_{t-1}, S_{t-1})
Sets q:  i   the two values
         ii  the two values + the ages (at step t) of the inputs holding them
         iii as ii + the step t
Usage:  python -B pairs_exact.py A [sets] [groups] [tag] [seed offset] [reference size]   (writes out_A<tag>.txt beside this script)
A state is stored by age: column a of X holds x_{t-a}; columns a > t are -inf.
"""
import sys
sys.dont_write_bytecode = True
import time
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
wts = np.load(ROOT / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz")
w = wts["W_ih"].astype(np.float64)[:, 0]
W = wts["W_hh"].astype(np.float64)
o = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]
ev, EV = np.linalg.eig(W[np.ix_(o, o)])
k = np.argmin(np.abs(ev - 0.9735))
assert abs(ev[k].imag) < 1e-12 and abs(ev[k].real - 0.9735) < 1e-3
l = np.real(np.linalg.inv(EV)[k])
l = l / (l @ W[o, 4])
L16 = np.zeros(16)
L16[o] = l / w[4]                      # y = h_t @ L16

AGES = np.arange(10)[None, :]
TS = np.arange(2, 10)                  # the possible steps
K = 16


def run_y(X):
    seq = np.where(np.isfinite(X), X, 0.0)      # zeros in front of the sequence
    h = np.zeros((len(X), 16))
    for a in range(9, -1, -1):                   # oldest input first
        h = np.maximum(seq[:, a:a + 1] * w + h @ W.T, 0.0)
    return h @ L16


def natural(rng, n):
    t = rng.integers(2, 10, n)
    X = rng.standard_normal((n, 10))
    X[AGES > t[:, None]] = -np.inf
    return t, X


def top(X, k):
    X = X.copy()
    r = np.arange(len(X))
    vals, ages = [], []
    for _ in range(k):
        a = X.argmax(1)
        vals.append(X[r, a])
        ages.append(a)
        X[r, a] = -np.inf
    return vals, ages


def stats(X):
    (M, S, T), (aM, aS, _) = top(X, 3)                 # of x_0..x_t
    (Mo, So), (aMo, aSo) = top(X[:, 1:], 2)            # of x_0..x_{t-1}
    x0 = X[:, 0]
    case = (x0 > So).astype(int) + (x0 > Mo)           # 0 below S_{t-1}, 1 new runner-up, 2 new maximum
    return dict(M=M, S=S, T=T, aM=aM, aS=aS, Mo=Mo, So=So, aMo=aMo + 1, aSo=aSo + 1, case=case,
                t=np.isfinite(X).sum(1) - 1)


QKEYS = dict(A=("M", "S", "aM", "aS"), B=("M", "So", "aM", "aSo"),
             C=("Mo", "S", "aMo", "aS"), D=("Mo", "So", "aMo", "aSo"))


def trunc(rng, lo, hi):
    """N(0,1) restricted to the open interval (lo, hi), by inverse CDF in the more accurate tail."""
    u = rng.random(lo.shape)
    u[u == 0] = 0.5
    up = lo > 0
    a = np.where(up, ndtr(-hi), ndtr(lo))
    b = np.where(up, ndtr(-lo), ndtr(hi))
    x = ndtri(a + u * (b - a))
    x = np.where(up, -x, x)
    return np.clip(x, np.maximum(np.nextafter(lo, np.inf), -40), np.minimum(np.nextafter(hi, -np.inf), 40))


def draw_t(rng, wt):
    """wt: (G, 8) weights of the steps 2..9. Returns (G*K,) steps, K per row."""
    cdf = np.cumsum(wt, 1)
    cdf /= cdf[:, -1:]
    u = 1.0 - rng.random((len(wt), K))                 # in (0, 1]
    t = 2 + (cdf[:, None, :] < u[:, :, None]).sum(-1)
    return np.minimum(t, 9).ravel()


def distinct(rng, first, t):
    """Two different ages, uniform on first..t."""
    n = t - first + 1
    a1 = first + np.floor(rng.random(len(t)) * n).astype(int)
    a2 = first + np.floor(rng.random(len(t)) * (n - 1)).astype(int)
    return a1, a2 + (a2 >= a1)


def discrete(pair, mode, rng, m, s, aM, aS, t0):
    """Steps and ages of the G*K fresh states. m, s, aM, aS, t0: (G,) from the natural states."""
    rep = lambda v: np.repeat(v, K)
    p = ndtr(s)[:, None]
    if mode == "iii":
        return rep(t0), rep(aM), rep(aS)
    if mode == "ii":
        e = dict(A=1, B=2, C=1, D=2)[pair]
        wt = p ** (TS - e)
        if pair == "B":                                 # new maximum: t - 1 places for M_{t-1}
            wt = wt * np.where((aM == 0)[:, None], TS - 1, 1)
        wt = wt * (TS >= np.maximum(aM, aS)[:, None])
        return draw_t(rng, wt), rep(aM), rep(aS)
    # mode i: values only, so the ages (and the case, where the values leave it open) are drawn too
    if pair == "A":
        t = draw_t(rng, (TS + 1) * TS * p ** (TS - 1))
        a1, a2 = distinct(rng, 0, t)
    elif pair == "D":
        t = draw_t(rng, TS * (TS - 1) * p ** (TS - 2))
        a1, a2 = distinct(rng, 1, t)
    elif pair == "B":
        t = draw_t(rng, TS * (TS - 1) * p ** (TS - 2))
        a1, a2 = distinct(rng, 1, t)
        pm, ps = rep(ndtr(m)), rep(ndtr(s))
        newmax = rng.random(len(t)) * (2 * pm - ps) < pm - ps
        a1 = np.where(newmax, 0, a1)                    # a2 stays uniform on 1..t
    else:                                               # C
        eq = (m == s)[:, None]                          # new maximum: S_t = M_{t-1}
        t = draw_t(rng, np.where(eq, TS, TS ** 2) * p ** (TS - 1))
        a1 = 1 + np.floor(rng.random(len(t)) * t).astype(int)          # uniform on 1..t
        a2 = np.floor(rng.random(len(t)) * t).astype(int)              # uniform on 0..t without a1
        a2 = a2 + (a2 >= a1)
        a2 = np.where(rep(m == s), a1, a2)
    return t, a1, a2


def fill(pair, rng, t, m, s, aM, aS):
    n = len(t)
    r = np.arange(n)
    lo = np.full((n, 10), -np.inf)
    hi = np.repeat(s[:, None], 10, 1)                   # by default every other input is below s
    if pair == "B":
        nm = aM == 0                                    # x_t is a new maximum: M_{t-1} is in (s, m)
        j = 1 + np.floor(rng.random(n) * (t - 1)).astype(int)
        j = j + (j >= aS)                               # uniform on 1..t without aS
        lo[r[nm], j[nm]] = s[nm]
        hi[r[nm], j[nm]] = m[nm]
        hi[r[~nm], 0] = m[~nm]                          # otherwise x_t is anything below m
    elif pair == "C":
        nm = aS == aM                                   # S_t = M_{t-1}: x_t is a new maximum
        lo[r[nm], 0] = m[nm]
        hi[r[nm], 0] = np.inf
    elif pair == "D":
        hi[:, 0] = np.inf                               # x_t is free
    X = trunc(rng, lo, hi)
    X[r, aM] = m
    X[r, aS] = s
    X[AGES > t[:, None]] = -np.inf
    return X


FEAT = (["y", "y^2"] + [f"P(t={k})" for k in TS] + ["P(below)", "P(new runner-up)", "P(new max)"]
        + ["M_t", "S_t", "T_t", "M_(t-1)", "S_(t-1)", "x_t", "mean x^2"]
        + [f"P(age M_t={a})" for a in range(10)] + [f"P(age S_t={a})" for a in range(10)]
        + [f"y*1[t={k}]" for k in TS] + [f"y*1[case={c}]" for c in range(3)])


def features(X, st, y):
    fin = np.isfinite(X)
    cols = [y, y * y] + [st["t"] == k for k in TS] + [st["case"] == c for c in range(3)]
    cols += [st["M"], st["S"], st["T"], st["Mo"], st["So"], X[:, 0],
             np.where(fin, X, 0.0).__pow__(2).sum(1) / fin.sum(1)]
    cols += [st["aM"] == a for a in range(10)] + [st["aS"] == a for a in range(10)]
    cols += [y * (st["t"] == k) for k in TS] + [y * (st["case"] == c) for c in range(3)]
    return np.stack([np.asarray(c, float) for c in cols], 1)


class Acc:
    """Mean and standard error of rows added in pieces."""
    def __init__(self):
        self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def add(self, v):
        self.n += len(v)
        self.s1 = self.s1 + v.sum(0)
        self.s2 = self.s2 + (v * v).sum(0)

    def mean(self):
        return self.s1 / self.n

    def se(self):
        return np.sqrt(np.maximum(self.s2 / self.n - self.mean() ** 2, 0) / (self.n - 1))


def reference(rng, n=4_000_000, chunk=500_000):
    acc = Acc()
    for _ in range(n // chunk):
        t, X = natural(rng, chunk)
        acc.add(features(X, stats(X), run_y(X)))
    return acc


def one_set(pair, mode, seed, ref, out, G_total=400_000, G=25_000):
    rng = np.random.default_rng(seed)
    rep = lambda v: np.repeat(v, K)
    mu = ref.mean()[0]
    var_y = ref.mean()[1] - mu ** 2
    acc_v, acc_c3, acc_c4, acc_f = Acc(), Acc(), Acc(), Acc()
    acc_case = [Acc() for _ in range(3)]
    bad = 0
    for _ in range(G_total // G):
        t0, X0 = natural(rng, G)
        st0 = stats(X0)
        m, s, aM, aS = (st0[key] for key in QKEYS[pair])
        t, a1, a2 = discrete(pair, mode, rng, m, s, aM, aS, t0)
        X = fill(pair, rng, t, rep(m), rep(s), a1, a2)
        st = stats(X)
        # self-check 1: what q fixes, recomputed from the fresh states
        fm, fs, faM, faS = (st[key] for key in QKEYS[pair])
        ok = (fm == rep(m)) & (fs == rep(s)) & (st["t"] == t)
        if mode != "i":
            ok &= (faM == rep(aM)) & (faS == rep(aS))
        if mode == "iii":
            ok &= st["t"] == rep(t0)
        bad += int((~ok).sum())
        y = run_y(X)
        yg = y.reshape(G, K)
        v = yg.var(1, ddof=1)
        gm = yg.mean(1)
        y0 = run_y(X0)
        acc_v.add(v)
        for c in range(3):
            acc_case[c].add(v[st0["case"] == c])
        acc_c3.add((gm - mu) ** 2 - v / K + v)                  # expectation Var(y)
        acc_c4.add((y0 - gm) ** 2 * K / (K + 1))                # expectation V (natural state against its group)
        acc_f.add(features(X, st, y).reshape(G, K, -1).mean(1))
    V, se = acc_v.mean(), acc_v.se()
    name = dict(A="(M_t, S_t)", B="(M_t, S_(t-1))", C="(M_(t-1), S_t)", D="(M_(t-1), S_(t-1))")[pair]
    P = lambda *a: print(*a, file=out, flush=True)
    P(f"\n=== pair {pair} {name}, set ({mode}); {acc_v.n} groups of K={K}, seed {seed} ===")
    P(f"V = {V:.4f} +- {se:.4f}    V/Var(y) = {V / var_y:.4f} +- {se / var_y:.4f}    (Var(y) = {var_y:.4f})")
    for c, nm in enumerate(["x_t below S_(t-1)", "new runner-up", "new maximum"]):
        a = acc_case[c]
        P(f"   natural state {nm:18s}: share {a.n / acc_v.n:.4f}   V = {a.mean():.4f} +- {a.se():.4f}"
          f"   contribution {a.mean() * a.n / acc_v.n:.4f}")
    P(f"check 1 (fixed quantities recomputed): {bad} mismatches in {acc_v.n * K} fresh states")
    P(f"check 3: Var(group means) - V/K + V = {acc_c3.mean():.4f} +- {acc_c3.se():.4f}   against Var(y) = {var_y:.4f}"
      f"   (z = {(acc_c3.mean() - var_y) / acc_c3.se():+.2f})")
    P(f"check 4: K/(K+1) E[(y_natural - group mean)^2] = {acc_c4.mean():.4f} +- {acc_c4.se():.4f}"
      f"   (z against V = {(acc_c4.mean() - V) / np.hypot(acc_c4.se(), se):+.2f})")
    fm_, fse, rm, rse = acc_f.mean(), acc_f.se(), ref.mean(), ref.se()
    z = (fm_ - rm) / np.maximum(np.hypot(fse, rse), 1e-300)
    z[(fm_ == rm)] = 0.0
    P(f"check 2 (fresh states pooled against {ref.n} natural states): Var(y) fresh = {fm_[1] - fm_[0] ** 2:.4f}"
      f", natural = {var_y:.4f};  max |z| over {len(FEAT)} statistics = {np.abs(z).max():.2f}"
      f" ({FEAT[int(np.abs(z).argmax())]});  number with |z| > 3: {(np.abs(z) > 3).sum()}")
    P("   statistic            fresh      natural        z")
    for i, f in enumerate(FEAT):
        P(f"   {f:18s} {fm_[i]:10.5f} {rm[i]:10.5f} {z[i]:+8.2f}")
    return V, se, var_y


if __name__ == "__main__":
    pair = sys.argv[1]
    modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["i", "ii", "iii"]
    G_total = int(sys.argv[3]) if len(sys.argv) > 3 else 400_000
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    off = int(sys.argv[5]) if len(sys.argv) > 5 else 0          # seed offset for a replicate run
    n_ref = int(sys.argv[6]) if len(sys.argv) > 6 else 4_000_000
    t_start = time.time()
    ref = reference(np.random.default_rng(1000 + 10 * off + "ABCD".index(pair)), n_ref)
    with open(HERE / f"out_{pair}{tag}.txt", "w", encoding="utf-8") as out:
        print(f"runner eigenvalue {ev[k].real:.6f};  l @ W[o,4] = {l @ W[o, 4]:.6f};  w[4] = {w[4]:.4f}", file=out)
        for mode in modes:
            seed = 100 * (1 + "ABCD".index(pair)) + ["i", "ii", "iii"].index(mode) + 10 * off
            V, se, var_y = one_set(pair, mode, seed, ref, out, G_total)
            print(pair, mode, f"V = {V:.4f} +- {se:.4f}", f"ratio {V / var_y:.4f}", f"{time.time() - t_start:.0f} s", flush=True)
