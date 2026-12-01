"""V(q) = E[Var(y | q)] for the subsets q of size 1 and 2 of {M_{t-1}, S_{t-1}, M_t, S_t},
by exact conditional resampling.   y = runner coordinate / w[4].

A state is (t, a, b, u, places, others):  t uniform on 2..9,  a > b the two largest of x_0..x_{t-1},
u = x_t,  places = ordered pair of distinct steps in 0..t-1 (uniform),  others = the t-2 remaining
earlier inputs, iid N(0,1) given < b.   Joint density of (t, a, b, u):
    f = (1/8) t (t-1) phi(a) phi(b) Phi(b)^(t-2) phi(u),   a > b.
Every q is a function of (a, b, u) alone, so given (t, a, b) the places and the others keep their law.
Each sampler below draws (t, a, b, u) from f given q (derivations in the comments).

Run:  python -B pairs_exact.py  [groups]  [K]  [seed]  [subsets, e.g. Sp,M+Mp,M]        (output is printed)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr as F, ndtri

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                                   # workspace root
d = np.load(ROOT / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz")
w, W = d["W_ih"][:, 0].astype(float), d["W_hh"].astype(float)
O = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]        # all neurons except 4, 5, 9
lam, V = np.linalg.eig(W[np.ix_(O, O)])
k = np.argmin(np.abs(lam - 0.9735))
L = np.linalg.inv(V)[k]
L = np.real(L / (L @ W[O, 4]))                           # runner row, L @ W[o, 4] = 1

G = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000   # groups per subset
K = int(sys.argv[2]) if len(sys.argv) > 2 else 16        # fresh states per group
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20261125
CHUNK = 50_000                                           # groups per chunk
T = np.arange(2, 10.0)                                   # the eight steps
NAMES = ["Mp", "Sp", "M", "S"]                           # M_{t-1}, S_{t-1}, M_t, S_t
CASES = ["new max", "new runner-up", "below"]


def y_of(X):
    """X (N, 10), zeros in front of a state of length t+1  ->  y of the last state."""
    h = np.zeros((len(X), 16))
    for s in range(10):
        h = np.maximum(np.outer(X[:, s], w) + h @ W.T, 0)
    return h[:, O] @ L / w[4]


def values(X, t):
    """The four values and the case (0 new max, 1 new runner-up, 2 below) of states X (N, 10)."""
    P = np.where(np.arange(9) >= (9 - t)[:, None], X[:, :9], -np.inf)
    P = np.partition(P, 7, axis=1)
    a, b, u = P[:, 8], P[:, 7], X[:, 9]
    q = dict(Mp=a, Sp=b, M=np.maximum(a, u), S=np.maximum(b, np.minimum(a, u)))
    return q, np.where(u > a, 0, np.where(u > b, 1, 2))


def natural(n, rng):
    t = rng.integers(2, 10, n)
    X = rng.standard_normal((n, 10))
    X[:, :9][np.arange(9) < (9 - t)[:, None]] = 0
    return t, X


# ---- exact draws from truncated normals (strict inequalities are enforced) ----
def U(rng, n):
    return 1 - rng.random(n)                             # uniform on (0, 1]


def below(c, rng):                                       # N(0,1) given < c
    return np.minimum(ndtri(U(rng, np.shape(c)) * F(c)), np.nextafter(c, -np.inf))


def above(c, rng):                                       # N(0,1) given > c
    return np.maximum(-ndtri(U(rng, np.shape(c)) * F(-c)), np.nextafter(c, np.inf))


def between(lo, hi, rng):                                # N(0,1) given lo < . < hi
    z = ndtri(F(lo) + U(rng, lo.shape) * (F(hi) - F(lo)))
    return np.clip(z, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))


def max_below(n, c, rng):                                # largest of n iid N(0,1) given all < c
    return np.minimum(ndtri(F(c) * U(rng, c.shape) ** (1 / n)), np.nextafter(c, -np.inf))


def draw(wts, rng):
    """One column index per row, with probability proportional to wts (N, m)."""
    cum = np.cumsum(wts, axis=1)
    j = (cum < (rng.random(len(wts)) * cum[:, -1])[:, None]).sum(1)
    return np.minimum(j, wts.shape[1] - 1)


def pw(c, e):                                            # Phi(c)^e for every step, shape (N, 8)
    return F(c)[:, None] ** e


# ---- the conditional laws of (t, a, b, u) given q.  phi = density, Phi = cdf of N(0,1). ----
# Integrals used:  int_{b<c} (t-1) phi(b) Phi(b)^(t-2) db = Phi(c)^(t-1);  int_{a<c} t phi(a) Phi(a)^(t-1) da = Phi(c)^t.
def s_Mp(q, rng):          # density of (t, a): (1/8) t phi(a) Phi(a)^(t-1)  ->  P(t) ~ t Phi(a)^(t-1)
    a = q["Mp"]
    t = 2 + draw(T * pw(a, T - 1), rng)
    return t, a, max_below(t - 1, a, rng), rng.standard_normal(len(a))


def s_Sp(q, rng):          # density of (t, b): (1/8) t(t-1) phi(b) Phi(b)^(t-2) (1-Phi(b))  ->  P(t) ~ t(t-1) Phi(b)^(t-2)
    b = q["Sp"]
    t = 2 + draw(T * (T - 1) * pw(b, T - 2), rng)
    return t, above(b, rng), b, rng.standard_normal(len(b))


def s_M(q, rng):           # M_t = c.  new max (u = c, a < c): phi(c) Phi(c)^t;  else (a = c, u < c): t phi(c) Phi(c)^t
    c = q["M"]
    j = draw(np.hstack([pw(c, T), T * pw(c, T)]), rng)
    t, new = 2 + j % 8, j < 8
    a = np.where(new, max_below(t, c, rng), c)
    return t, a, max_below(t - 1, a, rng), np.where(new, c, below(c, rng))


def s_S(q, rng):           # S_t = d.  new max (a = d, u > d): t phi(d) Phi(d)^(t-1) (1-Phi(d));  new runner-up
    d = q["S"]             # (u = d, a > d > b): the same;  below (b = d, a > d, u < d): (t-1) times that.
    j = draw(np.hstack([T * pw(d, T - 1), T * pw(d, T - 1), T * (T - 1) * pw(d, T - 1)]), rng)
    t, case = 2 + j % 8, j // 8
    hi, lo = above(d, rng), max_below(t - 1, d, rng)
    a = np.where(case == 0, d, hi)
    b = np.where(case == 2, d, lo)
    u = np.where(case == 0, hi, np.where(case == 1, d, below(d, rng)))
    return t, a, b, u


def s_Mp_Sp(q, rng):       # density of (t, a, b): (1/8) t(t-1) phi(a) phi(b) Phi(b)^(t-2);  u is free
    a, b = q["Mp"], q["Sp"]
    return 2 + draw(T * (T - 1) * pw(b, T - 2), rng), a, b, rng.standard_normal(len(a))


def s_M_S(q, rng):         # (c, d).  new max (u = c, a = d, b < d): t phi(c) phi(d) Phi(d)^(t-1);  new runner-up
    c, d = q["M"], q["S"]  # (a = c, u = d, b < d): the same;  below (a = c, b = d, u < d): (t-1) times that.
    j = draw(np.hstack([T * pw(d, T - 1), T * pw(d, T - 1), T * (T - 1) * pw(d, T - 1)]), rng)
    t, case = 2 + j % 8, j // 8
    a = np.where(case == 0, d, c)
    b = np.where(case == 2, d, max_below(t - 1, d, rng))
    u = np.where(case == 0, c, np.where(case == 1, d, below(d, rng)))
    return t, a, b, u


def s_Mp_M(q, rng):        # (a, c).  c > a: new max, u = c, density t phi(a) Phi(a)^(t-1) phi(c).
    a, c = q["Mp"], q["M"]  # c = a: the event u < a, mass t phi(a) Phi(a)^(t-1) * Phi(a).
    eq = c == a
    t = 2 + draw(T * pw(a, T - 1) * np.where(eq, F(a), 1)[:, None], rng)
    return t, a, max_below(t - 1, a, rng), np.where(eq, below(a, rng), c)


def s_Mp_S(q, rng):        # (a, d).  d = a: new max (u > a), mass t phi(a) Phi(a)^(t-1) (1-Phi(a)).
    a, d = q["Mp"], q["S"]  # d < a: new runner-up (u = d, b < d): t phi(a) phi(d) Phi(d)^(t-1);  below (b = d, u < d): (t-1) times that.
    eq = (d == a)[:, None]
    j = draw(np.hstack([T * pw(d, T - 1), np.where(eq, 0, T * (T - 1) * pw(d, T - 1))]), rng)
    t, bel = 2 + j % 8, j >= 8
    b = np.where(bel, d, max_below(t - 1, d, rng))       # for d = a this is the largest of t-1 below a
    u = np.where(eq[:, 0], above(a, rng), np.where(bel, below(d, rng), d))
    return t, a, b, u


def s_Sp_M(q, rng):        # (b, c).  new max (u = c, b < a < c): t(t-1) phi(b) Phi(b)^(t-2) phi(c) (Phi(c)-Phi(b));
    b, c = q["Sp"], q["M"]  # else (a = c, u < c): t(t-1) phi(b) Phi(b)^(t-2) phi(c) Phi(c).  No equality tells them apart.
    base = T * (T - 1) * pw(b, T - 2)
    j = draw(np.hstack([base * (F(c) - F(b))[:, None], base * F(c)[:, None]]), rng)
    t, new = 2 + j % 8, j < 8
    return t, np.where(new, between(b, c, rng), c), b, np.where(new, c, below(c, rng))


def s_Sp_S(q, rng):        # (b, d).  d = b: below (a > b, u < b), mass t(t-1) phi(b) Phi(b)^(t-2) (1-Phi(b)) Phi(b).
    b, d = q["Sp"], q["S"]  # d > b: new max (a = d, u > d) and new runner-up (u = d, a > d) have the same density
    eq = d == b            #        t(t-1) phi(b) Phi(b)^(t-2) phi(d) (1-Phi(d)): a fair coin.
    t = 2 + draw(T * (T - 1) * pw(b, T - 2) * np.where(eq, F(b), 1)[:, None], rng)
    new, hi = rng.random(len(b)) < 0.5, above(d, rng)
    a = np.where(eq | ~new, hi, d)
    u = np.where(eq, below(b, rng), np.where(new, hi, d))
    return t, a, b, u


def s_all(q, rng):         # reference (not asked): all four fixed.  (a, b) known, u known unless "below" (then u < b);
    a, b = q["Mp"], q["Sp"]  # P(t) ~ t(t-1) Phi(b)^(t-2) in every case.
    u = np.where(q["S"] == b, below(b, rng), np.where(q["M"] > a, q["M"], q["S"]))
    return 2 + draw(T * (T - 1) * pw(b, T - 2), rng), a, b, u


SUBSETS = {"Mp": s_Mp, "Sp": s_Sp, "M": s_M, "S": s_S, "Mp,Sp": s_Mp_Sp, "Mp,M": s_Mp_M, "Mp,S": s_Mp_S,
           "Sp,M": s_Sp_M, "Sp,S": s_Sp_S, "M,S": s_M_S, "Mp,Sp,M,S": s_all}


def build(t, a, b, u, rng):
    """Sequences (N, 10): zeros, then x_0..x_{t-1} with a, b at uniform places and the others < b, then u."""
    n = len(t)
    X = below(np.broadcast_to(b[:, None], (n, 9)).copy(), rng)
    pa = rng.integers(0, t)
    pb = (pa + 1 + rng.integers(0, t - 1)) % t
    X[np.arange(n), 9 - t + pa] = a
    X[np.arange(n), 9 - t + pb] = b
    X[np.arange(9) < (9 - t)[:, None]] = 0
    return np.column_stack([X, u])


def stats(t, X, y):
    """Per-state statistics (N, 36) whose means are compared between fresh and natural states."""
    q, case = values(X, t)
    onehot_t = t[:, None] == np.arange(2, 10)
    onehot_c = case[:, None] == np.arange(3)
    cols = [y, y ** 2, *[q[n] for n in NAMES], *onehot_t.T, *onehot_c.T, *(y[:, None] * onehot_t).T,
            *(y[:, None] ** 2 * onehot_t).T, *(y[:, None] * onehot_c).T]
    return np.column_stack(cols).astype(float)


STAT_NAMES = (["E y", "E y^2"] + ["E " + n for n in NAMES] + [f"P(t={s})" for s in range(2, 10)]
              + ["P(" + c + ")" for c in CASES] + [f"E y 1[t={s}]" for s in range(2, 10)]
              + [f"E y^2 1[t={s}]" for s in range(2, 10)] + ["E y 1[" + c + "]" for c in CASES])


def zline(z):
    return ("y %.2f, y^2 %.2f | values %s | t %s | cases %s\n       y by t %s | y^2 by t %s | y by case %s" % (
        z[0], z[1], np.round(z[2:6], 2), np.round(z[6:14], 2), np.round(z[14:17], 2),
        np.round(z[17:25], 2), np.round(z[25:33], 2), np.round(z[33:36], 2)))


def main():
    rng = np.random.default_rng(SEED)
    print(f"runner eigenvalue {lam[k].real:.6f}   w[4] = {w[4]:.4f}   groups G = {G}, K = {K}, seed {SEED}")
    sys.path.insert(0, str(ROOT / "1-algzoo-second-argmax-432/mechanistic-report/hide"))
    import modes
    np.set_printoptions(precision=5, suppress=True, linewidth=200)   # common.py sets a coarser precision
    print(f"max |L - LEFT['runner'] of modes.py| = {np.abs(L - np.real(modes.LEFT['runner'])).max():.2e}")

    # natural reference: 8 M states
    n_ref, ys, s1, sq = 8_000_000, [], 0, 0
    for _ in range(8):
        t, X = natural(1_000_000, rng)
        st = stats(t, X, y_of(X))
        ys.append(st[:, 0]); s1 += st.sum(0); sq += (st ** 2).sum(0)
    r_mean = s1 / n_ref
    r_se = np.sqrt((sq / n_ref - r_mean ** 2) / n_ref)
    mu = r_mean[0]
    dev2 = (np.concatenate(ys) - mu) ** 2
    var_y, var_y_se = dev2.mean(), dev2.std() / np.sqrt(n_ref)
    print(f"natural states ({n_ref}): mean y = {mu:.4f}, Var(y) = {var_y:.4f} +- {var_y_se:.4f}")
    exact_c = np.array([np.mean(1 / (T + 1)), np.mean(1 / (T + 1)), np.mean((T - 1) / (T + 1))])
    print("natural shares minus exact:  t", np.round(r_mean[6:14] - 1 / 8, 5), " cases", np.round(r_mean[14:17] - exact_c, 5), flush=True)

    table = []
    only = sys.argv[4].split("+") if len(sys.argv) > 4 else list(SUBSETS)   # e.g. Sp,M+Mp,M
    for name in only:
        sampler, fixed = SUBSETS[name], name.split(",")
        s2, gm, dn, gstat, diff, bad = [], [], [], [], [], 0
        for _ in range(G // CHUNK):
            t0, X0 = natural(CHUNK, rng)                 # natural states that supply q
            st0 = stats(t0, X0, y_of(X0))
            q = {n: np.repeat(st0[:, 2 + NAMES.index(n)], K) for n in fixed}
            t, a, b, u = sampler(q, rng)
            X = build(t, a, b, u, rng)
            y = y_of(X)
            st = stats(t, X, y)
            bad += sum(int((st[:, 2 + NAMES.index(n)] != q[n]).sum()) for n in fixed)   # check (a)
            yg = y.reshape(CHUNK, K)
            s2.append(yg.var(1, ddof=1)); gm.append(yg.mean(1))
            dn.append((st0[:, 0] - yg.mean(1)) ** 2 * K / (K + 1))                      # check (d)
            gstat.append(st.reshape(CHUNK, K, -1).mean(1))
            diff.append(gstat[-1] - st0)                 # fresh group mean minus the natural state that gave q
        s2, gm, dn, gstat, diff = map(np.concatenate, (s2, gm, dn, gstat, diff))
        Vq, se = s2.mean(), s2.std(ddof=1) / np.sqrt(G)
        # (b) pooled fresh states against the natural reference (z1), and paired with the natural states
        #     that supplied q (z2: their noise in q cancels; statistics that are functions of q give 0)
        z1 = (gstat.mean(0) - r_mean) / np.sqrt(gstat.var(0, ddof=1) / G + r_se ** 2)
        sd = diff.std(0, ddof=1)
        z2 = np.where(sd > 1e-9, diff.mean(0) / np.maximum(sd, 1e-9) * np.sqrt(G), 0)
        tot = (gm - gm.mean()) ** 2 * G / (G - 1) + (1 - 1 / K) * s2     # (c) Var(group means) - V/K + V
        pv = gstat[:, 1] - 2 * mu * gstat[:, 0] + mu ** 2                # pooled fresh variance of y about mu
        print(f"\n=== fixed: {name} ===")
        print(f"V = {Vq:.4f} +- {se:.4f}    V/Var(y) = {Vq / var_y:.4f} +- {se / var_y:.4f}")
        print(f"(a) fixed values that differ from q: {bad} of {G * K * len(fixed)}")
        print(f"    largest |fresh group mean - natural| of the fixed values: {max(np.abs(diff[:, 2 + NAMES.index(n)]).max() for n in fixed):.1e}")
        print(f"(b) pooled fresh: mean y {gstat[:, 0].mean():.4f} (natural {mu:.4f}), Var y {pv.mean():.4f} +- "
              f"{pv.std() / np.sqrt(G):.4f} (natural {var_y:.4f})")
        print("    t shares     ", np.round(gstat[:, 6:14].mean(0), 5), " exact 0.125")
        print("    case shares  ", np.round(gstat[:, 14:17].mean(0), 5), " exact", np.round(exact_c, 5))
        print("    value means  ", np.round(gstat[:, 2:6].mean(0), 4), " natural", np.round(r_mean[2:6], 4), " (order Mp Sp M S)")
        print("    z against the natural reference: " + zline(z1))
        print(f"       largest |z|: {np.abs(z1).max():.2f} ({STAT_NAMES[np.abs(z1).argmax()]})")
        print("    z paired with the natural states that gave q: " + zline(z2))
        print(f"       largest |z|: {np.abs(z2).max():.2f} ({STAT_NAMES[np.abs(z2).argmax()]})")
        print(f"(c) total variance: {tot.mean():.4f} +- {tot.std() / np.sqrt(G):.4f}   (Var(y) = {var_y:.4f} +- {var_y_se:.4f})")
        print(f"(d) E[(y of the natural state - group mean)^2] K/(K+1) = {dn.mean():.4f} +- {dn.std() / np.sqrt(G):.4f}   (should equal V)", flush=True)
        table.append((name, Vq, se, Vq / var_y, se / var_y, dn.mean(), dn.std() / np.sqrt(G), tot.mean(),
                      tot.std() / np.sqrt(G), np.abs(z1).max(), np.abs(z2).max(), bad))

    print("\n\nSUMMARY   (Mp = M_{t-1}, Sp = S_{t-1}, M = M_t, S = S_t;  Var(y) = %.4f +- %.4f;  G = %d, K = %d, seed %d)" % (var_y, var_y_se, G, K, SEED))
    print(f"{'fixed':<11}{'V':>9}{'s.e.':>8}{'V/Var(y)':>10}{'s.e.':>8}{'check d':>9}{'s.e.':>8}{'total':>9}{'s.e.':>8}{'max|z1|':>8}{'max|z2|':>8}{'bad':>5}")
    for r in table:
        print(f"{r[0]:<11}{r[1]:>9.4f}{r[2]:>8.4f}{r[3]:>10.4f}{r[4]:>8.4f}{r[5]:>9.4f}{r[6]:>8.4f}{r[7]:>9.4f}{r[8]:>8.4f}{r[9]:>8.2f}{r[10]:>8.2f}{r[11]:>5d}")


if __name__ == "__main__":
    main()
