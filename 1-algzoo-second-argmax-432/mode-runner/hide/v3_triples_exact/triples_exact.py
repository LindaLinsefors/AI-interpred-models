"""V(q) = E[Var(y | q)] by exact conditional resampling, for the four triples of
{M_{t-1}, S_{t-1}, M_t, S_t} and for the full set.  y = runner coordinate / w[4].

Notation in the code: n = t = number of earlier inputs x_0..x_{t-1} (2..9);
a = M_{t-1}, b = S_{t-1}, c = M_t, d = S_t; case 0 below, 1 new runner-up, 2 new maximum.
A state is stored right-aligned in a row of length 10: 9 - t zeros, then x_0..x_t.

Run:  python -B triples_exact.py [groups]      (output: triples_exact.txt)
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parents[3] / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz"
G = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000   # groups
K, CHUNK, N_REF, SEED = 16, 25_000, 4_000_000, 20261125
NS = np.arange(2, 10)
SUBSETS = {"all four": "", "without M_(t-1)": "a", "without S_(t-1)": "b", "without M_t": "c", "without S_t": "d"}

# ---------------------------------------------------------------- network and runner coordinate
_d = np.load(WEIGHTS)
w, W = _d["W_ih"][:, 0].astype(float), _d["W_hh"].astype(float)
o = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15]
lam, V = np.linalg.eig(W[np.ix_(o, o)])
k = np.argmin(np.abs(lam - 0.9735))
l = np.linalg.inv(V)[k].real
l /= l @ W[o, 4]


def y_of(X):
    """y at the last step for right-aligned sequences X (N, 10)."""
    h = np.zeros((len(X), 16))
    for s in range(10):
        h = np.maximum(X[:, s:s + 1] * w + h @ W.T, 0)
    return h[:, o] @ l / w[4]


# ---------------------------------------------------------------- states
def natural(N, rng):
    n = rng.integers(2, 10, N)
    X = rng.standard_normal((N, 10))
    X[np.arange(10) < 9 - n[:, None]] = 0
    return X, n


def values(X, n):
    """a, b, c, d and the case of each state."""
    old = np.sort(np.where(np.arange(9) >= 9 - n[:, None], X[:, :9], -np.inf), 1)
    a, b, x = old[:, -1], old[:, -2], X[:, 9]
    return a, b, np.maximum(a, x), np.maximum(b, np.minimum(a, x)), (x > b) * 1 + (x > a)


def below(bound, u):
    """N(0,1) conditioned on being < bound (u uniform on (0, 1])."""
    return np.minimum(ndtri(u * ndtr(bound)), np.nextafter(bound, -np.inf))


def draw_n(wts, u):
    """t from unnormalised weights (G, 8) over t = 2..9, by inverse cdf; u is (G, K)."""
    cdf = np.cumsum(wts, 1)
    return 2 + (u[:, :, None] * cdf[:, None, -1:] > cdf[:, None, :-1]).sum(-1)


def fresh(left_out, q, U):
    """Draw (t, M_{t-1}, S_{t-1}, x_t), each (G, K), from their exact conditional law given
    the values of q that are not left out.  The natural case is used only to couple the
    fair coin of 'without M_(t-1)' to the full set (it does not change the law)."""
    a, b, c, d, case = (v[:, None] for v in q)
    un, uc, ux, us = U
    pw = lambda p: p ** (NS - 2)                              # (G, 1) -> (G, 8)
    if left_out == "b":                                       # known: a, c, d
        nm = c > a                                            # new maximum, else runner-up or below
        n = draw_n(np.where(nm, NS * pw(ndtr(a)), NS**2 * pw(ndtr(d))), un)
        nr = ~nm & (uc * n <= 1)                              # new runner-up with probability 1/t
        top = below(np.where(nm, a, d), us ** (1 / (n - 1)))  # largest of t - 1 values below the bound
        return n, a + 0 * top, np.where(nm | nr, top, d), np.where(nm, c, np.where(nr, d, below(d, ux)))
    n = draw_n(NS * (NS - 1) * pw(ndtr(b)), un)
    if left_out == "":                                        # known: a, b, c, d
        xt = np.where(d == b, below(b, ux), np.where(c > a, c, d))
        return n, a + 0 * xt, b + 0 * xt, xt
    if left_out == "a":                                       # known: b, c, d
        as_runner = (uc <= 0.5) == (case == 1)                # fair coin: x_t = d (else x_t = c)
        is_below = (d == b) & (uc > -1)
        return (n, np.where(is_below | as_runner, c, d), b + 0 * uc,
                np.where(is_below, below(b, ux), np.where(as_runner, d, c)))
    if left_out == "c":                                       # known: a, b, d
        xt = np.where(d == b, below(b, ux), np.where(d == a, -below(-a, ux), d))
        return n, a + 0 * xt, b + 0 * xt, xt
    if left_out == "d":                                       # known: a, b, c
        xt = np.where(c > a, c, below(a, ux))
        return n, a + 0 * xt, b + 0 * xt, xt


def build(n, Mp, Sp, xt, Uo, keys):
    """Sequences from (t, M_{t-1}, S_{t-1}, x_t): the two top values at random distinct earlier
    places, the other earlier values iid N(0,1) conditioned on < S_{t-1}."""
    valid = np.arange(9) >= 9 - n[:, None]
    X = np.zeros((len(n), 10))
    X[:, :9] = np.where(valid, below(Sp[:, None], Uo), 0)
    order = np.argsort(np.where(valid, keys, 2), 1)
    r = np.arange(len(n))
    X[r, order[:, 0]], X[r, order[:, 1]], X[:, 9] = Mp, Sp, xt
    return X


# ---------------------------------------------------------------- features for the distribution check
FEATS = (["y", "(y-4)^2"] + [f"P(t={t})" for t in NS] + ["P(below)", "P(new runner-up)", "P(new maximum)"]
         + ["M_(t-1)", "S_(t-1)", "M_t", "S_t", "x_t", "mean of earlier inputs", "age of M_t", "age of S_(t-1)"]
         + [f"P(y>{v})" for v in (0, 2, 5, 9)]
         + [f"P(t={t},{cn})" for t in NS for cn in ("below", "new runner-up", "new maximum")])


def features(X, n, y):
    a, b, c, d, case = values(X, n)
    age = lambda v: 9 - np.argmax(X == v[:, None], 1)
    tc = (n[:, None] == NS)[:, :, None] & (case[:, None] == np.arange(3))[:, None, :]
    cols = ([y, (y - 4) ** 2] + list((n[:, None] == NS).T) + list((case[:, None] == np.arange(3)).T)
            + [a, b, c, d, X[:, 9], X[:, :9].sum(1) / n, age(c), age(b)] + [y > v for v in (0, 2, 5, 9)]
            + list(tc.reshape(len(n), -1).T))
    return np.column_stack(cols).astype(float)


def mean_se(F):
    return F.mean(0), F.std(0, ddof=1) / np.sqrt(len(F))


# ---------------------------------------------------------------- main
def main():
    out = open(HERE / "triples_exact.txt", "w", encoding="utf-8")

    def say(*s):
        print(*s); print(*s, file=out); out.flush()

    say(f"groups G = {G}, K = {K} fresh states per group, reference sample of {N_REF} natural states")
    say(f"runner eigenvalue {lam[k].real:.6f} (imag {lam[k].imag:.1e}), w[4] = {w[4]:.4f}")
    sys.path.insert(0, str(HERE.parents[2] / "mechanistic-report" / "hide"))
    import modes
    l16 = np.zeros(16); l16[modes.ORD] = np.real(modes.LEFT["runner"])
    say(f"max |l - LEFT['runner'] of modes.py| = {np.abs(l16[o] - l).max():.2e}")

    # zero-prefix identity: a state of length t+1 run on its own equals the padded run
    rng = np.random.default_rng(SEED)
    X, n = natural(2000, rng)
    err = 0
    for i in range(200):
        h = np.zeros(16)
        for x in X[i, 9 - n[i]:]:
            h = np.maximum(x * w + W @ h, 0)
        err = max(err, abs(h[o] @ l / w[4] - y_of(X[i:i + 1])[0]))
    say(f"zero-prefix identity, max |difference of y| over 200 states = {err:.1e}")

    # natural reference sample (independent of the groups)
    ref = []
    for i in range(N_REF // 400_000):
        X, n = natural(400_000, np.random.default_rng([SEED, 1, i]))
        ref.append(features(X, n, y_of(X)))
    ref = np.concatenate(ref)
    ref_m, ref_se = mean_se(ref)
    y_ref = ref[:, 0]
    var_y, var_y_se = y_ref.var(ddof=1), ((y_ref - y_ref.mean()) ** 2).std() / np.sqrt(N_REF)
    say(f"natural states: mean y = {ref_m[0]:.4f} +- {ref_se[0]:.4f}, Var(y) = {var_y:.4f} +- {var_y_se:.4f}")
    del ref

    s2 = {s: [] for s in SUBSETS}; gm = {s: [] for s in SUBSETS}; fm = {s: [] for s in SUBSETS}
    exact = {s: 0 for s in SUBSETS}; same_as_full = {s: 0 for s in SUBSETS}
    y_nat, case_nat, t_nat = [], [], []
    for ch in range(G // CHUNK):
        rng = np.random.default_rng([SEED, 2, ch])
        Xn, nn = natural(CHUNK, rng)
        q = values(Xn, nn)
        y_nat.append(y_of(Xn)); case_nat.append(q[4]); t_nat.append(nn)
        U = 1 - rng.random((4, CHUNK, K))                    # the same uniforms for every subset
        Uo, keys = 1 - rng.random((CHUNK * K, 9)), rng.random((CHUNK * K, 9))
        for s, left_out in SUBSETS.items():
            n, Mp, Sp, xt = (v.ravel() for v in np.broadcast_arrays(*fresh(left_out, q, U)))
            X = build(n, Mp, Sp, xt, Uo, keys)
            y = y_of(X)
            f = values(X, n)                                 # check (a): exact equality of the fixed values
            exact[s] += sum(int((f[j] != np.repeat(q[j], K)).sum()) for j in range(4) if "abcd"[j] not in left_out)
            Y = y.reshape(CHUNK, K)
            if s == "all four":
                Y_full = Y
            same_as_full[s] += int((Y == Y_full).sum())
            s2[s].append(Y.var(1, ddof=1)); gm[s].append(Y.mean(1))
            fm[s].append(features(X, n, y).reshape(CHUNK, K, -1).mean(1))
        print(f"chunk {ch + 1}/{G // CHUNK}", flush=True)
    y_nat, case_nat, t_nat = map(np.concatenate, (y_nat, case_nat, t_nat))
    s2 = {s: np.concatenate(v) for s, v in s2.items()}
    gm = {s: np.concatenate(v) for s, v in gm.items()}

    say("\n=== RESULT: V(q) = mean over groups of the unbiased within-group variance of y ===")
    say(f"{'fixed set':18s} {'V(q)':>8s} {'s.e.':>7s} {'V/Var(y)':>9s} {'s.e.':>7s}   {'rise over all four':>18s} {'s.e.':>7s} {'rise/Var(y)':>11s}")
    for s in SUBSETS:
        v, se = s2[s].mean(), s2[s].std(ddof=1) / np.sqrt(G)
        r = v / var_y
        rse = r * np.hypot(se / v, var_y_se / var_y)
        dlt = s2[s] - s2["all four"]
        say(f"{s:18s} {v:8.4f} {se:7.4f} {r:9.5f} {rse:7.5f}   {dlt.mean():18.4f} {dlt.std(ddof=1) / np.sqrt(G):7.4f} {dlt.mean() / var_y:11.5f}")
    say(f"Var(y) = {var_y:.4f} +- {var_y_se:.4f} (reference sample)")

    say("\n=== V(q) split by the case of the natural state that supplied q (mean within-group variance; share of groups) ===")
    for s in SUBSETS:
        say(f"{s:18s} " + "   ".join(
            f"{cn}: {s2[s][case_nat == j].mean():7.4f} +- {s2[s][case_nat == j].std(ddof=1) / np.sqrt((case_nat == j).sum()):.4f} ({(case_nat == j).mean():.4f})"
            for j, cn in enumerate(("below", "new runner-up", "new maximum"))))
    say("split by the step t of the natural state:")
    for s in SUBSETS:
        say(f"{s:18s} " + "  ".join(f"t={t}: {s2[s][t_nat == t].mean():6.3f}" for t in NS))

    say("\n=== CHECK (a): fixed values recomputed from the fresh states ===")
    for s in SUBSETS:
        say(f"{s:18s} mismatches: {exact[s]} of {G * K * (4 - len(SUBSETS[s]))} comparisons;"
            f"   fresh states with y identical to the 'all four' run: {same_as_full[s] / (G * K):.4f}")

    say("\n=== CHECK (b): pooled fresh states against natural states (z = difference / combined s.e.; fresh s.e. from group means) ===")
    show = ["y", "(y-4)^2"] + [f"P(t={t})" for t in NS] + ["P(below)", "P(new runner-up)", "P(new maximum)",
                                                         "M_(t-1)", "S_(t-1)", "M_t", "S_t", "x_t"]
    for s in SUBSETS:
        F = np.concatenate(fm[s])
        m, se = mean_se(F)
        z = (m - ref_m) / np.hypot(se, ref_se)
        pooled_var = (K - 1) / K * s2[s].mean() + gm[s].var(ddof=1)   # variance of all G*K fresh y
        say(f"\n-- {s}: largest |z| over all {len(FEATS)} features = {np.abs(z).max():.2f} ({FEATS[np.abs(z).argmax()]});"
            f" over the 24 cells (t, case): {np.abs(z[-24:]).max():.2f}")
        say(f"   variance of y, pooled fresh = {pooled_var:.4f}, natural = {var_y:.4f}")
        say(f"   {'feature':18s} {'fresh':>9s} {'s.e.':>7s} {'natural':>9s} {'s.e.':>7s} {'z':>6s}")
        for name in show:
            j = FEATS.index(name)
            say(f"   {name:18s} {m[j]:9.4f} {se[j]:7.4f} {ref_m[j]:9.4f} {ref_se[j]:7.4f} {z[j]:6.2f}")

    say("\n=== CHECK (c): law of total variance, and V from the covariance with the natural state ===")
    say("total = Var(group means) - V/K + V;   V_cov = Var(y_nat) - Cov(y_nat, group mean)  (both from the G groups)")
    for s in SUBSETS:
        mu = gm[s].mean()
        Tg = (gm[s] - mu) ** 2 * G / (G - 1) + (1 - 1 / K) * s2[s]
        tot, tse = Tg.mean(), Tg.std(ddof=1) / np.sqrt(G)
        mn = y_nat.mean()
        Cg = (y_nat - mn) ** 2 - (y_nat - mn) * (gm[s] - mu)
        say(f"{s:18s} Var(means) = {gm[s].var(ddof=1):8.4f}  total = {tot:8.4f} +- {tse:.4f}  Var(y) = {var_y:.4f} +- {var_y_se:.4f}"
            f"  z = {(tot - var_y) / np.hypot(tse, var_y_se):5.2f}   V_cov = {Cg.mean():.4f} +- {Cg.std(ddof=1) / np.sqrt(G):.4f}")
    out.close()


if __name__ == "__main__":
    main()
