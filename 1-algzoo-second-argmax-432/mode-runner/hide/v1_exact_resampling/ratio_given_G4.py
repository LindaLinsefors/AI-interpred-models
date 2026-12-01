"""Number 7: the median over G4 of sd(y | G4) / |E[y | G4]| among states with S_{t-1} > 0.

With K fresh states per group this median still drifts at K = 2048 (runner_given_G4.py), because y | G4 is
heavy-tailed. Here the part of the conditional distribution that has a known finite form is summed exactly:
given G4, the step t and the positions of M_{t-1} and S_{t-1} take one of 240 configurations c with probability
    w_c = P(t | G4) / (t (t-1))                                                      (derivation in lib.py)
and only the other inputs are drawn, n fresh states in every configuration. With m_c, v_c the mean and the
unbiased variance of y in configuration c,
    E[y | G4]   = sum_c w_c m_c
    Var(y | G4) = sum_c w_c v_c + sum_c w_c m_c^2 - (sum_c w_c m_c)^2 - sum_c w_c (1 - w_c) v_c / n     (unbiased)

Run:  python -B ratio_given_G4.py      (output: ratio_given_G4.txt beside this script; about 3 min)
"""
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
from lib import *

G7, N_IN, K_PLAIN = 10_000, 16, 256
CONF = np.array([(t, a, b) for t in STEPS for a in range(t) for b in range(t) if a != b])
T_C, AGE_M, AGE_S = CONF[:, 0], CONF[:, 0] - CONF[:, 1], CONF[:, 0] - CONF[:, 2]   # ages count back from x_t
LOG = open(HERE / "ratio_given_G4.txt", "w", encoding="utf-8")


def say(s=""):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def by_configuration(rng, src, n):
    """y of n fresh states in each of the 240 configurations of every group: (groups, 240, n)."""
    out = []
    for s in chunks(len(src["t"]), 100):
        ng = len(src["t"][s])
        g = {k: np.repeat(src[k][s], len(CONF) * n) for k in G4_KEYS + ["case"]}
        t, col_M, col_S = (np.tile(np.repeat(c, n), ng) for c in (T_C, 9 - AGE_M, 9 - AGE_S))
        D = describe(*given_G4(rng, g, t, (col_M, col_S)))
        assert all(np.array_equal(D[k], g[k]) for k in G4_KEYS) and np.array_equal(D["aMp"], 9 - col_M)
        out.append(D["y"].reshape(ng, len(CONF), n))
    return np.concatenate(out)


def moments(y, wgt):
    """E[y | G4], the unbiased Var(y | G4) and its within-configuration part, from y (groups, 240, n)."""
    n = y.shape[2]
    m, v = y.mean(2), y.var(2, ddof=1)
    mu, within = (wgt * m).sum(1), (wgt * v).sum(1)
    return mu, within + (wgt * m ** 2).sum(1) - mu ** 2 - (wgt * (1 - wgt) * v).sum(1) / n, within


t0 = time.time()
rng = np.random.default_rng(20261126)
src = population(rng, 2 * G7)
src = {k: v[src["Sp"] > 0][:G7] for k, v in src.items()}     # natural states with S_{t-1} > 0
assert len(src["t"]) == G7 and len(CONF) == 240
wgt = p_step(STEPS * (STEPS - 1), src["Sp"])[:, T_C - 2] / (T_C * (T_C - 1))
assert np.allclose(wgt.sum(1), 1)
say(f"{G7} groups with S_(t-1) > 0, 240 configurations, n = {N_IN} fresh states in each, seed 20261126")
y = by_configuration(rng, src, N_IN)
say(f"[{time.time() - t0:.0f} s] sampling done")

say("\n=== 7. median over G4 of sd(y | G4) / |E[y | G4]|, S_(t-1) > 0")
med = {}
for n in (2, 4, 8, N_IN):
    mu, V, within = moments(y[:, :, :n], wgt)
    r = np.sqrt(np.maximum(V, 0)) / np.abs(mu)
    med[n] = np.median(r)
    say(f"n = {n:2d} per configuration ({240 * n:4d} states per group): median = {pm(*median_se(r))}")
say(f"extrapolated to n = infinity, linear in 1/n from n = 8 and 16: {2 * med[16] - med[8]:.5f};  "
    f"from n = 4 and 8: {2 * med[8] - med[4]:.5f}")
say(f"at n = {N_IN}: quartiles {np.quantile(r, 0.25):.4g}, {np.quantile(r, 0.75):.4g};  5% and 95%: "
    f"{np.quantile(r, 0.05):.4g}, {np.quantile(r, 0.95):.4g};  number of groups with a negative variance estimate: {(V < 0).sum()}")
for c, name in enumerate(CASES):
    say(f"   {name:14s} ({(src['case'] == c).sum():5d} groups): median = {pm(*median_se(r[src['case'] == c]))}")
say(f"sd(y | G4): median {np.median(np.sqrt(np.maximum(V, 0))):.4g};   |E[y | G4]|: median {np.median(np.abs(mu)):.4g}")
say(f"E[Var(y | G4) | S_(t-1) > 0] = {pm(*mean_se(V))}   (number 6 again, from these groups);  "
    f"within-configuration part {pm(*mean_se(within))} = {within.mean() / V.mean():.4f} of it")

say("\n=== checks of the exact mixture against plain resampling of the same groups")
yP, _ = resample(rng, "G4", src, K_PLAIN, with_feats=False)
for label, dd in [("E[y | G4]: mixture - plain", mu - yP.mean(1)), ("Var(y | G4): mixture - plain", V - yP.var(1, ddof=1)),
                  ("(y_source - E[y | G4])^2 - Var(y | G4)", (src["y"] - mu) ** 2 - V)]:
    m, se = mean_se(dd)
    say(f"{label:40s} mean over groups = {pm(m, se)}   (z = {m / se:.2f})")
say(f"plain resampling, K = {K_PLAIN}: mean group variance {pm(*mean_se(yP.var(1, ddof=1)))},  median ratio "
    f"{pm(*median_se(yP.std(1, ddof=1) / np.abs(yP.mean(1))))}")

say("\n=== extra: where the variation at fixed G4 comes from")
say("E[y | G4, configuration] / E[y | G4], weighted mean over groups, by the ages of M_(t-1) (rows 1..9) and of")
say("S_(t-1) (columns 1..9), counted back from x_t. If y were a function of G4 alone, every entry would be 1.")
rel = y.mean(2) / mu[:, None]
for c, name in enumerate(CASES):
    sel = src["case"] == c
    say(f"-- {name}")
    for a in range(1, 10):
        cells = [(AGE_M == a) & (AGE_S == b) for b in range(1, 10)]
        say("   " + " ".join(f"{(wgt[sel][:, k] * rel[sel][:, k]).sum() / wgt[sel][:, k].sum():6.3f}" if k.any() else "     ."
                             for k in cells))
say(f"\n[{time.time() - t0:.0f} s] done")
LOG.close()
