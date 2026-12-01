"""V(q) = E[Var(y | q)] of the runner coordinate y by exact conditional resampling.

q = the two values of a pair (one maximum, one runner-up), optionally the age of the input
holding the maximum, optionally the age of the input holding the runner-up, optionally t.
Pairs: 1 (M_t, S_t), 2 (M_t, S_{t-1}), 3 (M_{t-1}, S_t), 4 (M_{t-1}, S_{t-1}).
Ages count back from the current step: x_{t-a} has age a. States are stored "by age":
X[:, a] = x_{t-a} for a <= t and 0 for a > t, so X[:, ::-1] is the state padded with zeros in front.

Run:  python -B v8_exact.py [groups] [K]      (output: v8_exact.txt beside this script)
"""
import os
import sys
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
G_TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
CHUNK = 20_000                      # groups per chunk
N_REF = 8_000_000                   # independent natural states for reference
WORKERS = 6
SEED_OFF = int(sys.argv[3]) if len(sys.argv) > 3 else 0     # non-zero: replicate with other seeds, the sixteen one-age sets only
OUT = HERE / ("v8_exact_smoke.txt" if G_TOTAL < 200_000 else f"v8_exact_replicate_seed{SEED_OFF}.txt" if SEED_OFF else "v8_exact.txt")

# ---------------------------------------------------------------- network and runner coordinate
wz = np.load(ROOT / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz")
w = wz["W_ih"].astype(np.float64).reshape(16)
W = wz["W_hh"].astype(np.float64)
o = np.array([0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15])
lam, Vr = np.linalg.eig(W[np.ix_(o, o)])
k_run = np.argmin(np.abs(lam - 0.9735))
assert abs(lam[k_run].imag) < 1e-12 and abs(lam[k_run].real - 0.9735) < 1e-3
l = np.linalg.inv(Vr)[k_run].real
l = l / (l @ W[o, 4])
WT = np.ascontiguousarray(W.T)
AR = np.arange(10)
T = np.arange(2, 10)                # the possible steps


def y_of(X):
    h = np.zeros((len(X), 16))
    for a in range(9, -1, -1):      # oldest input first; ages > t hold zeros
        h = np.maximum(X[:, a, None] * w + h @ WT, 0.0)
    return h[:, o] @ l / w[4]


# ---------------------------------------------------------------- statistics of states
def stats(t, X):
    """Values and ages of M_t, S_t, T_t (third of x_0..x_t), M_{t-1}, S_{t-1}; case 0 below / 1 new runner-up / 2 new max."""
    r = np.arange(len(t))
    Z = np.where(AR[None, :] <= t[:, None], X, -np.inf)
    top = np.argsort(-Z, axis=1)[:, :3]
    Zp = Z.copy()
    Zp[:, 0] = -np.inf
    topp = np.argsort(-Zp, axis=1)[:, :2]
    d = dict(aM=top[:, 0], aS=top[:, 1], aMp=topp[:, 0], aSp=topp[:, 1])
    d.update(M=Z[r, d["aM"]], S=Z[r, d["aS"]], T3=Z[r, top[:, 2]], Mp=Z[r, d["aMp"]], Sp=Z[r, d["aSp"]], x0=X[:, 0])
    d["case"] = np.where(d["aM"] == 0, 2, np.where(d["aS"] == 0, 1, 0))
    return d


PAIRS = {1: ("M", "S", "aM", "aS"), 2: ("M", "Sp", "aM", "aSp"), 3: ("Mp", "S", "aMp", "aS"), 4: ("Mp", "Sp", "aMp", "aSp")}
PAIR_NAME = {1: "M_t, S_t", 2: "M_t, S_(t-1)", 3: "M_(t-1), S_t", 4: "M_(t-1), S_(t-1)"}
AGE_KEYS = ["aM", "aS", "aMp", "aSp"]
VAL_KEYS = ["M", "S", "Mp", "Sp", "x0", "T3"]
COLS = (["y", "(y-mu)^2"] + [f"t={k}" for k in T] + ["case below", "case new S", "case new M"]
        + [f"{a}={k}" for a in AGE_KEYS for k in range(10)] + [f"mean {v}" for v in VAL_KEYS] + [f"y*[t={k}]" for k in T])


def stat_matrix(t, d, y, mu):
    cols = [y, (y - mu) ** 2]
    cols += [(t == k).astype(float) for k in T]
    cols += [(d["case"] == c).astype(float) for c in range(3)]
    cols += [(d[a] == k).astype(float) for a in AGE_KEYS for k in range(10)]
    cols += [d[v] for v in VAL_KEYS]
    cols += [y * (t == k) for k in T]
    return np.stack(cols, axis=1)


JOINT = [f"t={k} & case {c}" for k in T for c in range(3)] + [f"t={k} & {a}={j}" for a in AGE_KEYS for k in T for j in range(10)]
COLS_ALL = COLS + JOINT


def joint_counts(t, d, g, per):
    """Frequencies of the cells (t, case) and (t, age) for each of the four ages, per group of `per` consecutive states."""
    grp = np.repeat(np.arange(g), per)
    blocks = [np.bincount(grp * 24 + (t - 2) * 3 + d["case"], minlength=g * 24).reshape(g, 24)]
    for a in AGE_KEYS:
        blocks.append(np.bincount(grp * 80 + (t - 2) * 10 + d[a], minlength=g * 80).reshape(g, 80))
    return np.concatenate(blocks, axis=1) / per


def natural(rng, n):
    t = rng.integers(2, 10, n)
    X = rng.standard_normal((n, 10)) * (AR[None, :] <= t[:, None])
    return t, X


# ---------------------------------------------------------------- sampling helpers
def sample_t(rng, wt, tf):
    if tf is not None:
        return tf
    c = np.cumsum(wt, axis=1)
    u = rng.random(len(c)) * c[:, -1]
    return np.minimum((u[:, None] >= c).sum(1), 7) + 2


def rand_excl(rng, lo, hi, excl):
    """Uniform integer in [lo, hi] without excl (no effect if excl is outside the range)."""
    inr = (excl >= lo) & (excl <= hi)
    cnt = hi - lo + 1 - inr
    j = lo + np.minimum(np.floor(rng.random(len(hi)) * cnt).astype(np.int64), cnt - 1)
    return j + (inr & (j >= excl))


def below(rng, b, shape):
    """N(0,1) conditioned on x < b."""
    u = rng.random(shape)
    u[u == 0] = 0.5
    return np.minimum(ndtri(u * ndtr(b)), np.nextafter(b, -np.inf))


def above(rng, b):
    return -below(rng, -b, b.shape)


def between(rng, lo, hi):
    """N(0,1) conditioned on lo < x < hi (computed in the lower tail for accuracy)."""
    flip = lo > 0
    a = np.where(flip, -hi, lo)
    b = np.where(flip, -lo, hi)
    z = ndtri(ndtr(a) + rng.random(a.shape) * (ndtr(b) - ndtr(a)))
    z = np.clip(z, np.nextafter(a, np.inf), np.nextafter(b, -np.inf))
    return np.where(flip, -z, z)


def finish(t, X):
    X[AR[None, :] > t[:, None]] = 0.0
    return t, X


# ---------------------------------------------------------------- exact conditional samplers
# Arguments: the pair's maximum value, its runner-up value, fixed age of the maximum (or None),
# fixed age of the runner-up (or None), fixed t (or None). All arrays have one row per fresh state.

def pair1(rng, m, s, aM, aS, tf, same=None):
    """(M_t, S_t): weight Phi(s)^(t-1) per placement of two distinct ages in 0..t."""
    n = len(m); r = np.arange(n); zero = np.zeros(n, np.int64)
    base = ndtr(s)[:, None] ** (T - 1)
    if aM is not None and aS is not None:
        wt = base * (T >= np.maximum(aM, aS)[:, None])
    elif aM is not None or aS is not None:
        wt = base * T * (T >= (aM if aM is not None else aS)[:, None])
    else:
        wt = base * (T + 1) * T
    t = sample_t(rng, wt, tf)
    if aM is None and aS is None:
        aM = rand_excl(rng, zero, t, zero - 1)
    if aS is None:
        aS = rand_excl(rng, zero, t, aM)
    if aM is None:
        aM = rand_excl(rng, zero, t, aS)
    X = below(rng, s[:, None], (n, 10))
    X[r, aM] = m
    X[r, aS] = s
    return finish(t, X)


def pair4(rng, m, s, aM, aS, tf, same=None):
    """(M_{t-1}, S_{t-1}): weight Phi(s)^(t-2) per placement of two distinct ages in 1..t; x_t free."""
    n = len(m); r = np.arange(n); one = np.ones(n, np.int64)
    base = ndtr(s)[:, None] ** (T - 2)
    if aM is not None and aS is not None:
        wt = base * (T >= np.maximum(aM, aS)[:, None])
    elif aM is not None or aS is not None:
        wt = base * (T - 1) * (T >= (aM if aM is not None else aS)[:, None])
    else:
        wt = base * T * (T - 1)
    t = sample_t(rng, wt, tf)
    if aM is None and aS is None:
        aM = rand_excl(rng, one, t, one - 2)
    if aS is None:
        aS = rand_excl(rng, one, t, aM)
    if aM is None:
        aM = rand_excl(rng, one, t, aS)
    X = below(rng, s[:, None], (n, 10))
    X[:, 0] = rng.standard_normal(n)
    X[r, aM] = m
    X[r, aS] = s
    return finish(t, X)


def pair2(rng, m, s, aM, aS, tf, same=None):
    """(M_t, S_{t-1}) = (m, s).
    Case N (x_t = m new maximum; hidden M_{t-1} in (s, m) at one of t-1 prefix ages):
        weight (t-1) Phi(s)^(t-2) (Phi(m) - Phi(s)) per age of S_{t-1} in 1..t.
    Case not N (m in the prefix, x_t < m free): weight Phi(s)^(t-2) Phi(m) per placement of two distinct ages in 1..t."""
    n = len(m); r = np.arange(n); one = np.ones(n, np.int64)
    Pm, Ps = ndtr(m), ndtr(s)
    base = Ps[:, None] ** (T - 2)
    if aM is not None:
        isN = aM == 0
        if aS is not None:
            wt = base * np.where(isN[:, None], T - 1, 1) * (T >= np.maximum(aM, aS)[:, None])
        else:
            wt = base * np.where(isN[:, None], T * (T - 1), T - 1) * (T >= aM[:, None])
    elif aS is not None:
        wt = base * (T - 1) * (T >= aS[:, None])
    else:
        wt = base * T * (T - 1)
    t = sample_t(rng, wt, tf)
    if aM is None:
        isN = rng.random(n) < (Pm - Ps) / (2 * Pm - Ps)
        if aS is None:
            aM = np.where(isN, 0, rand_excl(rng, one, t, one - 2))
            aS = rand_excl(rng, one, t, aM)
        else:
            aM = np.where(isN, 0, rand_excl(rng, one, t, aS))
    elif aS is None:
        aS = rand_excl(rng, one, t, aM)
    aH = rand_excl(rng, one, t, aS)                 # age of the hidden M_{t-1}, used in case N only
    X = below(rng, s[:, None], (n, 10))
    X[:, 0] = below(rng, m, n)                      # case not N: x_t < m
    hid = between(rng, s, m)
    X[r[isN], aH[isN]] = hid[isN]
    X[r, aS] = s
    X[r, aM] = m
    return finish(t, X)


def pair3(rng, m, s, aM, aS, tf, same):
    """(M_{t-1}, S_t) = (m, s).
    same (s = m, one input, x_t > m new maximum): weight Phi(m)^(t-1) (1 - Phi(m)) per age in 1..t.
    s < m: weight Phi(s)^(t-1) per placement (age of M_{t-1} in 1..t, age of S_t in 0..t, distinct);
           age of S_t = 0 is the new-runner-up case, otherwise x_t < s."""
    n = len(m); r = np.arange(n); one = np.ones(n, np.int64); zero = np.zeros(n, np.int64)
    base = ndtr(s)[:, None] ** (T - 1)
    sm = same[:, None]
    if aM is not None and aS is not None:
        wt = base * (T >= np.maximum(aM, aS)[:, None])
    elif aM is not None:
        wt = base * np.where(sm, 1, T) * (T >= aM[:, None])
    elif aS is not None:
        wt = base * np.where(sm, 1, np.where(aS[:, None] == 0, T, T - 1)) * (T >= aS[:, None])
    else:
        wt = base * np.where(sm, T, T * T)
    t = sample_t(rng, wt, tf)
    if aM is None and aS is None:
        aM = rand_excl(rng, one, t, one - 2)
        aS = np.where(same, aM, rand_excl(rng, zero, t, aM))
    elif aS is None:
        aS = np.where(same, aM, rand_excl(rng, zero, t, aM))
    elif aM is None:
        aM = np.where(same, aS, rand_excl(rng, one, t, aS))
    X = below(rng, s[:, None], (n, 10))
    X[:, 0] = np.where(same, above(rng, m), X[:, 0])
    X[r, aS] = s
    X[r, aM] = m
    return finish(t, X)


SAMPLER = {1: pair1, 2: pair2, 3: pair3, 4: pair4}


# ---------------------------------------------------------------- one set
class Acc:
    """Running mean and standard error of rows."""
    def __init__(self):
        self.n = 0; self.s = 0.0; self.ss = 0.0
    def add(self, x):
        x = np.asarray(x, float)
        self.n += len(x); self.s = self.s + x.sum(0); self.ss = self.ss + (x ** 2).sum(0)
    def mean(self):
        return self.s / max(self.n, 1)
    def se(self):
        m = self.mean()
        return np.sqrt(np.maximum(self.ss / max(self.n, 1) - m ** 2, 0) / max(self.n, 1))


def run_set(args):
    pair, fixM, fixS, fixT, seed, ref_mean, ref_se, mu, var_y, var_y_se = args
    rng = np.random.default_rng(seed)
    vM, vS, kM, kS = PAIRS[pair]
    accV, accC, accStat, accU, accYbar = Acc(), [Acc(), Acc(), Acc()], Acc(), Acc(), Acc()
    bad = dict(values=0, ageM=0, ageS=0, t=0)
    for g0 in range(0, G_TOTAL, CHUNK):
        g = min(CHUNK, G_TOTAL - g0)
        t0, X0 = natural(rng, g)
        d0 = stats(t0, X0)
        rep = lambda x: np.repeat(x, K)
        qm, qs = rep(d0[vM]), rep(d0[vS])
        qaM, qaS = rep(d0[kM]), rep(d0[kS])
        qt = rep(t0)
        same = qaM == qaS                                    # only possible for pair 3 (new maximum)
        t, X = SAMPLER[pair](rng, qm, qs, qaM if fixM else None, qaS if fixS else None, qt if fixT else None, same)
        d = stats(t, X)
        bad["values"] += int(((d[vM] != qm) | (d[vS] != qs)).sum())
        if fixM: bad["ageM"] += int((d[kM] != qaM).sum())
        if fixS: bad["ageS"] += int((d[kS] != qaS).sum())
        if fixT: bad["t"] += int((t != qt).sum())
        y = y_of(X)
        yg = y.reshape(g, K)
        s2 = yg.var(axis=1, ddof=1)
        ybar = yg.mean(axis=1)
        accV.add(s2)
        for c in range(3):
            accC[c].add(s2[d0["case"] == c])
        accStat.add(np.concatenate([stat_matrix(t, d, y, mu).reshape(g, K, -1).mean(axis=1), joint_counts(t, d, g, K)], axis=1))
        accU.add((ybar - mu) ** 2 + (1 - 1 / K) * s2)
        accYbar.add(ybar)
    V, Vse = accV.mean(), accV.se()
    fm, fs = accStat.mean(), accStat.se()
    den = np.sqrt(fs ** 2 + ref_se ** 2)
    z = np.where(den > 0, (fm - ref_mean) / np.where(den > 0, den, 1), 0.0)
    total = accU.mean() - (accYbar.mean() - mu) ** 2          # Var(group means) - V/K + V
    name = f"pair {pair} ({PAIR_NAME[pair]}); fixed: values" + (", age of maximum" if fixM else "") + (", age of runner-up" if fixS else "") + (", t" if fixT else "")
    free_keys = [k for k, f in ((kM, fixM), (kS, fixS)) if not f]
    idx = lambda pre: [i for i, c in enumerate(COLS) if c.startswith(pre)]
    i_joint = list(range(len(COLS), len(COLS_ALL)))
    zmax = lambda ii: float(np.abs(z[ii]).max()) if len(ii) else float("nan")
    i_t, i_case, i_val, i_yt = idx("t="), idx("case"), idx("mean "), idx("y*[")
    i_free = [i for k in free_keys for i in idx(k + "=")]
    i_ages = [i for k in AGE_KEYS for i in idx(k + "=")]
    lines = [f"=== {name}",
             f"V = {V:.4f} +- {Vse:.4f}   V/Var(y) = {V / var_y:.4f} +- {np.hypot(Vse / var_y, V * var_y_se / var_y ** 2):.4f}   ({accV.n} groups, K = {K})",
             "V by case of the natural state: " + "; ".join(f"{nm} {a.mean():.4f} +- {a.se():.4f} (n={a.n})" for nm, a in zip(["below S_(t-1)", "new runner-up", "new maximum"], accC)),
             f"exactness, number of fresh states that differ from q: {bad}",
             f"pooled fresh: mean y {fm[0]:.4f} +- {fs[0]:.4f} (natural {ref_mean[0]:.4f}), Var y {fm[1] - (fm[0] - mu) ** 2:.4f} +- {fs[1]:.4f} (natural {var_y:.4f} +- {var_y_se:.4f})",
             f"Var(group means) - V/K + V = {total:.4f} +- {accU.se():.4f}   (Var(y) natural {var_y:.4f} +- {var_y_se:.4f}; z = {(total - var_y) / np.hypot(accU.se(), var_y_se):+.2f})",
             f"max |z| fresh against natural: mean y {abs(z[0]):.2f}, Var y {abs(z[1]):.2f}, t {zmax(i_t):.2f}, cases {zmax(i_case):.2f}, free age(s) {zmax(i_free):.2f}, all four ages {zmax(i_ages):.2f}, value means {zmax(i_val):.2f}, mean y by t {zmax(i_yt):.2f}, joint cells (t, case) and (t, each age) {zmax(i_joint):.2f}",
             "  t distribution fresh:   " + " ".join(f"{v:.4f}" for v in fm[i_t]),
             "  cases fresh / natural:  " + " ".join(f"{v:.4f}" for v in fm[i_case]) + "  /  " + " ".join(f"{v:.4f}" for v in ref_mean[i_case]),
             ]
    for k in free_keys:
        ii = idx(k + "=")
        lines.append(f"  free age {k} fresh:   " + " ".join(f"{v:.4f}" for v in fm[ii]))
        lines.append(f"  free age {k} natural: " + " ".join(f"{v:.4f}" for v in ref_mean[ii]))
    lines.append("  value means fresh / natural (" + ", ".join(VAL_KEYS) + "): " + " ".join(f"{v:.4f}" for v in fm[i_val]) + "  /  " + " ".join(f"{v:.4f}" for v in ref_mean[i_val]))
    worst = np.argsort(-np.abs(z))[:3]
    lines.append("  three largest |z|: " + "; ".join(f"{COLS_ALL[i]} z={z[i]:+.2f} (fresh {fm[i]:.5f}, natural {ref_mean[i]:.5f})" for i in worst))
    return dict(text="\n".join(lines) + "\n\n", pair=pair, fixM=fixM, fixS=fixS, fixT=fixT, V=V, se=Vse, cases=[(a.mean(), a.se()) for a in accC],
                bad=sum(bad.values()), zall=float(np.abs(z).max()), total=total, total_se=accU.se(), z=z)


def main():
    t_start = time.time()
    out = open(OUT, "w", encoding="utf-8")
    # check of the runner vector against modes.py of the mechanistic report (optional)
    try:
        sys.path.insert(0, str(ROOT / "1-algzoo-second-argmax-432/mechanistic-report/hide"))
        import modes
        out.write(f"max |l - real(LEFT['runner'])| = {np.abs(l - np.real(modes.LEFT['runner'])).max():.2e}; ORD equal: {list(modes.ORD) == list(o)}\n")
    except Exception as e:                                   # noqa
        out.write(f"modes.py not compared: {e!r}\n")
    out.write(f"eigenvalue {lam[k_run].real:.6f}, w[4] = {w[4]:.4f}, groups = {G_TOTAL}, K = {K}\n")
    # reference natural sample
    # first pass for the mean of y, second pass (same seed, same states) for all statistics
    mu_acc = Acc()
    rng = np.random.default_rng(1 + SEED_OFF)
    for _ in range(N_REF // 400_000):
        mu_acc.add(y_of(natural(rng, 400_000)[1]))
    mu = float(mu_acc.mean())
    ref, refj = Acc(), 0.0
    rng = np.random.default_rng(1 + SEED_OFF)
    for _ in range(N_REF // 400_000):
        t, X = natural(rng, 400_000)
        d = stats(t, X)
        ref.add(stat_matrix(t, d, y_of(X), mu))
        refj = refj + joint_counts(t, d, 1, 400_000)[0] * 400_000
    pj = refj / ref.n
    ref_mean = np.concatenate([ref.mean(), pj])
    ref_se = np.concatenate([ref.se(), np.sqrt(pj * (1 - pj) / ref.n)])
    var_y, var_y_se = float(ref_mean[1]), float(ref_se[1])
    out.write(f"natural reference ({ref.n} states): mean y = {mu:.4f}, Var(y) = {var_y:.4f} +- {var_y_se:.4f}\n")
    out.write("natural shares of cases (below, new runner-up, new maximum): " + " ".join(f"{v:.4f}" for v in ref_mean[10:13]) + "\n\n")
    print(f"Var(y) = {var_y:.4f} +- {var_y_se:.4f}", flush=True)
    res = []
    combos = [(1, 0, 0), (0, 1, 0), (1, 0, 1), (0, 1, 1), (0, 0, 0), (1, 1, 0), (0, 0, 1), (1, 1, 1)]
    jobs = [(pair, fM, fS, fT, 1000 + 10 * pair + ci + 100_000 * SEED_OFF, ref_mean, ref_se, mu, var_y, var_y_se)
            for pair in (1, 2, 3, 4) for ci, (fM, fS, fT) in enumerate(combos) if ci < 4 or not SEED_OFF]
    with Pool(WORKERS) as pool:
        for r_ in pool.imap(run_set, jobs):
            res.append(r_)
            out.write(r_["text"])
            out.flush()
            print(f"pair {r_['pair']} {r_['fixM'], r_['fixS'], r_['fixT']}: V = {r_['V']:.4f} +- {r_['se']:.4f}, bad {r_['bad']}, max|z| {r_['zall']:.2f}   elapsed {time.time() - t_start:.0f} s", flush=True)
    # summary
    lab = {(1, 0, 0): "(a) age of max", (0, 1, 0): "(b) age of runner-up", (1, 0, 1): "(c) age of max, t", (0, 1, 1): "(d) age of runner-up, t",
           (0, 0, 0): "values only", (1, 1, 0): "both ages", (0, 0, 1): "values, t", (1, 1, 1): "both ages, t"}
    out.write("SUMMARY\n")
    out.write(f"{'pair':18s} {'set':24s} {'V':>8s} {'se':>7s} {'V/Var':>7s} | {'below':>14s} {'new runner-up':>14s} {'new maximum':>14s} | bad  max|z|  total-var check\n")
    for r_ in res:
        c = " ".join(f"{m_:6.3f}+-{s_:5.3f}" for m_, s_ in r_["cases"])
        out.write(f"{PAIR_NAME[r_['pair']]:18s} {lab[(r_['fixM'], r_['fixS'], r_['fixT'])]:24s} {r_['V']:8.4f} {r_['se']:7.4f} {r_['V'] / var_y:7.4f} | {c} | {r_['bad']:3d}  {r_['zall']:5.2f}  {r_['total']:.3f}+-{r_['total_se']:.3f}\n")
    allz = np.concatenate([r_["z"] for r_ in res])
    nz = allz[allz != 0]
    out.write(f"\nall z-scores of the distribution checks: {len(nz)} non-trivial, rms {np.sqrt((nz ** 2).mean()):.3f}, share |z| > 2: {(np.abs(nz) > 2).mean():.4f}, share |z| > 3: {(np.abs(nz) > 3).mean():.4f}, max {np.abs(nz).max():.2f}\n")
    out.write(f"total time {time.time() - t_start:.0f} s\n")
    out.close()
    print(open(OUT, encoding="utf-8").read().split("SUMMARY")[1])


if __name__ == "__main__":
    main()
