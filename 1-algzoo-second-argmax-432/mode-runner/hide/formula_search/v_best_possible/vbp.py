"""Independent estimate of the best possible variance left, V = E[Var(y | allowed)] / Var(y | case),
for the seven cases of (a(M_t), a(S_t)), by exact conditional resampling.

States are stored by age: A[:, a] = x_{t-a} for a <= t, 0 for a > t. The network input is A[:, ::-1]
(zeros in front), which gives the same final state as x_0..x_t.

Sufficient statistics of the allowed quantities:
  main case (>1,>1): (M_t, a(M_t), S_t, a(S_t)). Given them, t has weight F(S_t)^(t-1) on
    t = max(a(M_t), a(S_t))..9 and the other t-1 inputs are iid N(0,1) below S_t.
  other cases: the allowed set is equivalent to (M_{t-2}, S_{t-2}, their ages, x_{t-1}, x_t), since the
    top two of the prefixes t-1 and t are the top two of {M_{t-2}, S_{t-2}, x_{t-1}, x_t}.
    t = 2 is revealed (S_{t-2} = 0 with age 2 = age of M_{t-2}), and then all three inputs are known.
    For t >= 3: weight F(S_{t-2})^(t-3) on t = max(ages)..9, the other t-3 inputs iid below S_{t-2}.
Usage: python -B vbp.py [G per case] [K per group] [seed]
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import time
import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "mechanistic-report" / "hide"))
from common import w, W, ORD          # noqa: E402
from modes import LEFT                # noqa: E402

R = np.real(LEFT["runner"]) / w[4]
CASES = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]   # 2 means ">1"
NAMES = ["(0,1)", "(0,>1)", "(1,0)", "(1,>1)", "(>1,0)", "(>1,1)", "(>1,>1)"]


def y_of(A, chunk=1_000_000):
    out = np.empty(len(A))
    for i in range(0, len(A), chunk):
        X = A[i:i + chunk, ::-1]
        h = np.zeros((len(X), 16))
        for s in range(10):
            h = np.maximum(X[:, s, None] * w + h @ W.T, 0.0)
        out[i:i + chunk] = h[:, ORD] @ R
    return out


def natural(n, rng):
    t = rng.integers(2, 10, n)
    A = rng.standard_normal((n, 10))
    A[np.arange(10)[None, :] > t[:, None]] = 0.0
    return A, t


def top2(A, t, k):
    """Top two (values, ages) among inputs of age k..t. Missing second: value 0, age 2 (only k=2, t=2)."""
    ages = np.arange(10)[None, :]
    V = np.where((ages >= k) & (ages <= t[:, None]), A, -np.inf)
    o = np.argsort(-V, axis=1, kind="stable")[:, :2]
    v = np.take_along_axis(V, o, 1)
    miss = ~np.isfinite(v[:, 1])
    v[miss, 1] = 0.0
    o[miss, 1] = 2
    return v[:, 0], o[:, 0], v[:, 1], o[:, 1]


def stats(A, t):
    d = {}
    for k in (0, 1, 2):
        d[f"M{k}"], d[f"aM{k}"], d[f"S{k}"], d[f"aS{k}"] = top2(A, t, k)
    d["x0"], d["x1"] = A[:, 0], A[:, 1]
    d["case"] = case_of(d["aM0"], d["aS0"])
    return d


def case_of(aM, aS):
    cm, cs = np.minimum(aM, 2), np.minimum(aS, 2)
    c = np.full(len(aM), -1)
    for i, (a, b) in enumerate(CASES):
        c[(cm == a) & (cs == b)] = i
    return c


def draw_t(F, tmin, power_off, K, rng):
    """t in tmin..9 with weight F^(t - power_off); returns (G, K)."""
    ts = np.arange(2, 10)[None, :]
    logw = np.where(ts >= tmin[:, None], (ts - power_off) * np.log(F)[:, None], -np.inf)
    p = np.exp(logw - logw.max(1, keepdims=True))
    c = np.cumsum(p / p.sum(1, keepdims=True), 1)
    u = rng.random((len(F), K))
    return 2 + (u[:, :, None] > c[:, None, :]).sum(2).clip(max=7)


def trunc_below(S, shape, rng):
    """iid N(0,1) below S (S of shape (G,)), output shape (G, K, 10)."""
    F = ndtr(S)[:, None, None]
    x = ndtri(rng.random(shape) * F)
    return np.minimum(x, np.nextafter(S, -np.inf)[:, None, None])


def resample(d, idx, main, K, rng):
    """K fresh states from the population given the allowed quantities of anchors idx. Returns A (G*K,10), t."""
    G = len(idx)
    ages = np.arange(10)[None, None, :]
    g = np.arange(G)[:, None]
    k = np.arange(K)[None, :]
    if main:
        M, aM, S, aS = (d[n][idx] for n in ("M0", "aM0", "S0", "aS0"))
        t = draw_t(ndtr(S), np.maximum(aM, aS), 1, K, rng)
        A = trunc_below(S, (G, K, 10), rng)
        A[g, k, aM[:, None]] = M[:, None]
        A[g, k, aS[:, None]] = S[:, None]
    else:
        M, aM, S, aS, x0, x1 = (d[n][idx] for n in ("M2", "aM2", "S2", "aS2", "x0", "x1"))
        is2 = (aM == 2) & (aS == 2)
        t = draw_t(ndtr(S), np.maximum(np.maximum(aM, aS), 3), 3, K, rng)
        t[is2] = 2
        A = trunc_below(S, (G, K, 10), rng)
        A[:, :, 0] = x0[:, None]
        A[:, :, 1] = x1[:, None]
        A[g, k, aM[:, None]] = M[:, None]
        A[g, k, np.where(is2, 9, aS)[:, None]] = S[:, None]   # at t = 2 the fake S is not an input
    A[ages > t[:, :, None]] = 0.0
    return A.reshape(G * K, 10), t.reshape(-1)


def main():
    G = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 731
    rng = np.random.default_rng(seed)
    t0 = time.time()
    # anchors and an independent natural sample for Var(y | case) and the mean checks
    An, tn = natural(int(G / 0.045), rng)
    dn = stats(An, tn)
    Ar, tr = natural(4_000_000, rng)
    dr = stats(Ar, tr)
    yr = y_of(Ar)
    print(f"seed {seed}, G = {G}, K = {K}; natural samples made in {time.time() - t0:.0f} s")
    fixed_main = ["M0", "aM0", "S0", "aS0", "case"]
    fixed_spec = ["M0", "aM0", "S0", "aS0", "M1", "aM1", "S1", "aS1", "M2", "aM2", "S2", "aS2",
                  "x0", "x1", "case"]
    print(f"{'case':8s} {'P(case)':>8s} {'Var(y)':>8s} {'V %':>8s} {'SE %':>6s}  "
          f"{'z mean t':>8s} {'z mean y':>8s} {'z var y':>8s} {'z y^2':>6s} {'rank chi2/df':>12s}  mism")
    rows = []
    for ci, name in enumerate(NAMES):
        main_case = ci == 6
        idx = np.flatnonzero(dn["case"] == ci)[:G]
        assert len(idx) == G, (name, len(idx))
        sel = dr["case"] == ci
        y_nat, t_nat = yr[sel], tr[sel]
        var_case = y_nat.var(ddof=1)
        s2, gm, gm2, tm, ranks, mism, nt2 = [], [], [], [], [], 0, 0
        pd_y, pd_y2, pd_t = [], [], []
        y_anchor = y_of(An[idx])
        for c0 in range(0, G, 10_000):
            ii = idx[c0:c0 + 10_000]
            A, t = resample(dn, ii, main_case, K, rng)
            dd = stats(A, t)
            for n in (fixed_main if main_case else fixed_spec):
                a = np.repeat(dn[n][ii], K)
                mism += int(np.sum(a != dd[n]))
            y = y_of(A).reshape(len(ii), K)
            s2.append(y.var(1, ddof=1))
            gm.append(y.mean(1))
            gm2.append((y ** 2).mean(1))
            tm.append(t.reshape(len(ii), K).mean(1))
            ya = y_anchor[c0:c0 + 10_000]
            ties = (y == ya[:, None]).sum(1)          # t = 2 anchors: the group is a point mass
            ranks.append((y < ya[:, None]).sum(1) + rng.integers(0, ties + 1))
            pd_y.append(y.mean(1) - ya)
            pd_y2.append((y ** 2).mean(1) - ya ** 2)
            pd_t.append(t.reshape(len(ii), K).mean(1) - tn[ii])
        s2, gm, gm2, tm, ranks = map(np.concatenate, (s2, gm, gm2, tm, ranks))
        zp = [np.mean(a) / (np.std(a) / np.sqrt(G)) for a in map(np.concatenate, (pd_t, pd_y, pd_y2))]
        V = s2.mean() / var_case
        # SE: groups are independent; denominator from len(y_nat) independent states
        k4 = np.mean((y_nat - y_nat.mean()) ** 4) / var_case ** 2
        se = V * np.sqrt(s2.var(ddof=1) / G / s2.mean() ** 2 + (k4 - 1) / len(y_nat))

        def z(dmeans, nat):
            return (dmeans.mean() - nat.mean()) / np.sqrt(dmeans.var(ddof=1) / G + nat.var(ddof=1) / len(nat))
        z_t = z(tm, t_nat)
        z_y = z(gm, y_nat)
        z_y2 = z(gm2, y_nat ** 2)
        # variance of drawn y vs natural Var(y|case): total var of drawn = mean of gm2 - (mean gm)^2
        var_drawn = gm2.mean() - gm.mean() ** 2
        # bootstrap-free SE of var_drawn via delta on group quantities
        q = gm2 - 2 * gm.mean() * gm
        se_vd = np.sqrt(q.var(ddof=1) / G + (k4 - 1) * var_case ** 2 / len(y_nat))
        z_v = (var_drawn - var_case) / se_vd
        cnt = np.bincount(ranks, minlength=K + 1)
        chi2 = ((cnt - G / (K + 1)) ** 2 / (G / (K + 1))).sum() / K
        rows.append((name, sel.mean(), var_case, 100 * V, 100 * se))
        print(f"{name:8s} {sel.mean():8.4f} {var_case:8.3f} {100 * V:8.3f} {100 * se:6.3f}  "
              f"{z_t:8.2f} {z_y:8.2f} {z_v:8.2f} {z_y2:6.2f} {chi2:12.3f}  {mism}"
              + f"   paired z (t, y, y^2): {zp[0]:5.2f} {zp[1]:5.2f} {zp[2]:5.2f}"
              + (f"   (t=2 anchors: {np.mean(tn[idx] == 2):.3f})" if not main_case else ""), flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
