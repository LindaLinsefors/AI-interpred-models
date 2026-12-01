"""Two extra checks for triples_exact.py (output: check_extra.txt).

1. Sharper test of the conditional laws, without the network: one fresh state per natural state
   (so fresh states are independent), 8M groups.  The joint table of
   (t, case, bin of S_{t-1}, bin of M_t) of the fresh states is compared with that of 16M natural
   states, and the table of (t, case) with its exact value P = (1/8) * (t-1, 1, 1) / (t+1).
2. Direct test of 'M_t is not needed': in natural new-maximum states everything is kept except
   x_t, which is redrawn from N(0,1) conditioned on x_t > M_{t-1}.
"""
import sys
sys.dont_write_bytecode = True
import numpy as np
from triples_exact import HERE, NS, SUBSETS, SEED, natural, values, fresh, build, below, y_of

EB, EC = np.array([-0.2, 0.45, 1.0]), np.array([0.7, 1.2, 1.75])    # bin edges for S_{t-1} and M_t
NCELL = 8 * 3 * 4 * 4
out = open(HERE / "check_extra.txt", "w", encoding="utf-8")


def say(*s):
    print(*s); print(*s, file=out); out.flush()


def cells(n, a, b, c, d, case):
    idx = (((n - 2) * 3 + case) * 4 + np.searchsorted(EB, b)) * 4 + np.searchsorted(EC, c)
    return np.bincount(idx, minlength=NCELL)


# ---------------------------------------------------------------- 1. laws
CH, NG, NR = 1_000_000, 8, 16
ref = np.zeros(NCELL)
for i in range(NR):
    X, n = natural(CH, np.random.default_rng([SEED, 3, i]))
    ref += cells(n, *values(X, n))
cnt = {s: np.zeros(NCELL) for s in SUBSETS}
for i in range(NG):
    rng = np.random.default_rng([SEED, 4, i])
    Xn, nn = natural(CH, rng)
    q = values(Xn, nn)
    U = 1 - rng.random((4, CH, 1))
    Uo, keys = 1 - rng.random((CH, 9)), rng.random((CH, 9))
    for s, left_out in SUBSETS.items():
        n, Mp, Sp, xt = (v.ravel() for v in np.broadcast_arrays(*fresh(left_out, q, U)))
        cnt[s] += cells(n, *values(build(n, Mp, Sp, xt, Uo, keys), n))
Nf, Nr = NG * CH, NR * CH
exact_tc = (np.column_stack([NS - 1, 0 * NS + 1, 0 * NS + 1]) / (8 * (NS[:, None] + 1))).ravel()
say(f"1. LAWS: {Nf} fresh states (one per natural state) against {Nr} natural states, {NCELL} cells (t, case, bin of S_(t-1), bin of M_t)")
say(f"   natural states against the exact table of (t, case): largest |z| = "
    f"{np.abs((ref.reshape(24, -1).sum(1) / Nr - exact_tc) / np.sqrt(exact_tc * (1 - exact_tc) / Nr)).max():.2f}")
for s in SUBSETS:
    pf, pr = cnt[s] / Nf, ref / Nr
    p = (cnt[s] + ref) / (Nf + Nr)
    ok = p * min(Nf, Nr) > 20
    z = (pf - pr)[ok] / np.sqrt(p[ok] * (1 - p[ok]) * (1 / Nf + 1 / Nr))
    ptc = cnt[s].reshape(24, -1).sum(1) / Nf
    ztc = (ptc - exact_tc) / np.sqrt(exact_tc * (1 - exact_tc) / Nf)
    say(f"   {s:18s} cells used {ok.sum()}: largest |z| = {np.abs(z).max():.2f}, sum z^2 = {(z**2).sum():.1f}"
        f" (expect about {ok.sum() - 1} +- {np.sqrt(2 * ok.sum()):.0f});   (t, case) against exact: largest |z| = {np.abs(ztc).max():.2f},"
        f" sum z^2 = {(ztc**2).sum():.1f} (expect about 23 +- 7)")

# ---------------------------------------------------------------- 2. x_t above a new maximum
K = 16
X, n = natural(1_000_000, np.random.default_rng([SEED, 5]))
a, b, c, d, case = values(X, n)
X, a = X[case == 2], a[case == 2]
xt = -below(-a[:, None], 1 - np.random.default_rng([SEED, 6]).random((len(a), K)))
Xf = np.repeat(X, K, 0)
Xf[:, 9] = xt.ravel()
Y = y_of(Xf).reshape(len(a), K)
slope = ((Y - Y.mean(1, keepdims=True)) * (xt - xt.mean(1, keepdims=True))).sum() / ((xt - xt.mean(1, keepdims=True)) ** 2).sum()
say(f"\n2. NEW-MAXIMUM STATES ({len(a)} natural states, x_t redrawn {K} times above M_(t-1), all else kept)")
say(f"   mean within-group variance of x_t = {xt.var(1, ddof=1).mean():.4f}")
say(f"   mean within-group variance of y   = {Y.var(1, ddof=1).mean():.5f} +- {Y.var(1, ddof=1).std() / np.sqrt(len(a)):.5f}")
say(f"   pooled within-group slope dy/dx_t = {slope:.5f}")
say(f"   share of groups in which y does not change at all = {(np.ptp(Y, 1) == 0).mean():.4f}")
say(f"   times the share of new-maximum states (1/8 sum 1/(t+1) = {np.mean(1 / (NS + 1)):.4f}): upper bound on the rise = "
    f"{Y.var(1, ddof=1).mean() * np.mean(1 / (NS + 1)):.5f}")
out.close()
