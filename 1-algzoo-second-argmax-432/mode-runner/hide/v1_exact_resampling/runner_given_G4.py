"""How much of the runner coordinate y is left once G4 = (M_{t-1}, S_{t-1}, M_t, S_t) is fixed?

Method: exact conditional resampling (definitions, derivation and samplers are in lib.py). Take G4 from a natural
state, draw K fresh states from the population's conditional distribution given G4, take the unbiased variance of
y within the group, and average over groups:  V4 = E[Var(y | G4)].

Run:  python -B runner_given_G4.py [groups] [K]      (output: runner_given_G4.txt beside this script; about 5 min)
"""
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
from lib import *

G = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000    # groups
K = int(sys.argv[2]) if len(sys.argv) > 2 else 16           # fresh states per group
N_NAT = 4_000_000                                           # natural states for the population moments
G_BIG, K_BIG = 10_000, 2048                                 # for number 7: fewer groups, many states each
LOG = open(HERE / "runner_given_G4.txt", "w", encoding="utf-8")


def say(s=""):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


t0 = time.time()
rng = np.random.default_rng(20261125)
say(f"groups G = {G}, fresh states per group K = {K}, natural states N = {N_NAT}, seed 20261125")

say("\n=== the runner coordinate")
u_val, u_vec = np.linalg.eig(A.T)                            # second route to l: eigenvector of A^T
u = np.real(u_vec[:, np.argmin(np.abs(u_val - lam[k_run]))])
u = u / (u @ W[o, 4])
say(f"eigenvalue {lam[k_run].real:.6f};  |l A - lambda l|_max = {np.abs(l @ A - lam[k_run].real * l).max():.2e};  "
    f"l @ W[o,4] = {l @ W[o, 4]:.12f};  w[4] = {w[4]:.6f}")
say(f"|l - eigenvector of A^T|_max = {np.abs(l - u).max():.2e}")
sys.path.insert(0, str(CASE_STUDY / "mechanistic-report" / "hide"))
import modes                                                # noqa: E402  (only for this comparison)
say(f"|l - real(modes.LEFT['runner'])|_max = {np.abs(l - np.real(modes.LEFT['runner'])).max():.2e}")
say("l on neurons " + str(o) + ":\n  " + np.array2string(l, precision=5, max_line_width=150))

say("\n=== check (a): zeros in front do not change the state")
x, t = natural(rng, 200_000)
diff = max(np.abs(last_state(x[t == k, 9 - k:]) - last_state(x[t == k])).max() for k in STEPS)
say(f"max |h_t(x_0..x_t) - h_9(0,..,0,x_0..x_t)| over 200000 states = {diff:.3e}")

nat = population(rng, N_NAT)                                 # reference sample of the population
src = population(rng, G)                                     # the states whose G4 define the groups
say(f"\n[{time.time() - t0:.0f} s] natural samples done")

say("\n=== 1. y over the population (natural states)")
mean_y, var_y = mean_se(nat["y"]), var_se(nat["y"])
say(f"mean of y = {pm(*mean_y)}      Var(y) = {pm(*var_y)}      sd(y) = {np.sqrt(var_y[0]):.5g}")
say("quantiles of y (1, 25, 50, 75, 99%): " + ", ".join(f"{q:.4g}" for q in np.quantile(nat["y"], [.01, .25, .5, .75, .99])))

say("\nP(t | G4) for t = 2..9, which depends on G4 only through S_(t-1):")
for s in (-1.0, 0.0, 1.0, 2.0):
    say(f"  S_(t-1) = {s:4.1f}: " + " ".join(f"{p:.4f}" for p in p_step(STEPS * (STEPS - 1), np.array([s]))[0]))

out = {name: resample(rng, name, src, K) for name in SAMPLERS}
S2 = {name: y.var(1, ddof=1) for name, (y, f) in out.items()}  # unbiased variance within each group
say(f"\n[{time.time() - t0:.0f} s] resampling done")


def line(label, s2, sel_src, sel_nat):
    """E[Var(y | condition)] over the selected groups, against Var(y) over the selected natural states."""
    v, se = mean_se(s2[sel_src])
    v0, se0 = var_se(nat["y"][sel_nat])
    say(f"{label:17s} share {sel_nat.mean():.5f}   E[Var(y|.)] = {pm(v, se):20s}  Var(y) = {pm(v0, se0):20s}"
        f"  ratio = {ratio(v, se, v0, se0)}")


everything = np.ones(G, bool), np.ones(N_NAT, bool)
say("\n=== 2. V4 = E[Var(y | G4)]")
line("all states", S2["G4"], *everything)
V4 = mean_se(S2["G4"])
say(f"largest R^2 of any function of G4: 1 - V4/Var(y) = {1 - V4[0] / var_y[0]:.5f};   sqrt(V4) = {np.sqrt(V4[0]):.5f}")
say("convergence: V4 from ten tenths of the groups: "
    + " ".join(f"{b.mean():.4f}" for b in np.array_split(S2["G4"], 10)))
say("group variances: quantiles (5, 25, 50, 75, 95, 99%) "
    + ", ".join(f"{q:.4g}" for q in np.quantile(S2["G4"], [.05, .25, .5, .75, .95, .99])))

say("\n=== 3. by case (the case is fixed by G4)")
for c, name in enumerate(CASES):
    line(name, S2["G4"], src["case"] == c, nat["case"] == c)
exact = [np.mean((STEPS - 1) / (STEPS + 1)), np.mean(1 / (STEPS + 1)), np.mean(1 / (STEPS + 1))]
say("exact shares: " + ", ".join(f"{n} {e:.5f}" for n, e in zip(CASES, exact)))

say("\n=== 4. by step, t fixed as part of the condition: E[Var(y | G4, t) | t]")
for k in STEPS:
    line(f"t = {k}", S2["G4, t"], src["t"] == k, nat["t"] == k)
line("all t", S2["G4, t"], *everything)

say("\n=== 5. V2 = E[Var(y | M_t, S_t)]  (t not fixed)")
line("all states", S2["(M_t, S_t)"], *everything)

say("\n=== 6. states with S_{t-1} > 0")
line("S_{t-1} > 0", S2["G4"], src["Sp"] > 0, nat["Sp"] > 0)
line("S_{t-1} <= 0", S2["G4"], src["Sp"] <= 0, nat["Sp"] <= 0)

say("\n=== 7. median over G4 of sd(y | G4) / |E[y | G4]|, states with S_{t-1} > 0, from K fresh states per group")
say("(the estimate still falls slowly with K, because y | G4 is heavy-tailed; ratio_given_G4.py gives the converged value)")
pos = src["Sp"] > 0
yA = out["G4"][0]
for k in sorted({8, K}):
    r = yA[pos, :k].std(1, ddof=1) / np.abs(yA[pos, :k].mean(1))
    say(f"K = {k:4d}, {pos.sum()} groups: median = {pm(*median_se(r))}")
big = {key: v[pos][:G_BIG] for key, v in src.items()}
yBig, _ = resample(rng, "G4", big, K_BIG, with_feats=False)
for k in (16, 64, 256, 512, 1024, K_BIG):
    r = yBig[:, :k].std(1, ddof=1) / np.abs(yBig[:, :k].mean(1))
    say(f"K = {k:4d}, {len(r)} groups: median = {pm(*median_se(r))}")
sd_big = yBig.std(1, ddof=1)
kurt = ((yBig - yBig.mean(1, keepdims=True)) ** 4).mean(1) / yBig.var(1) ** 2
say(f"   at K = {K_BIG}: quartiles of the ratio {np.quantile(r, 0.25):.4g}, {np.quantile(r, 0.75):.4g};  "
    f"5% and 95%: {np.quantile(r, 0.05):.4g}, {np.quantile(r, 0.95):.4g}")
say(f"   sd(y | G4) itself: median {np.median(sd_big):.4g}, quartiles {np.quantile(sd_big, 0.25):.4g}, "
    f"{np.quantile(sd_big, 0.75):.4g};   kurtosis of y | G4: median {np.median(kurt):.3g}, "
    f"quartiles {np.quantile(kurt, 0.25):.3g}, {np.quantile(kurt, 0.75):.3g}")
say(f"   same groups, mean of the group variances at K = {K_BIG}: {pm(*mean_se(sd_big ** 2))}   "
    f"at K = {K}: {pm(*mean_se(S2['G4'][pos][:G_BIG]))}")

say("\n=== extra (not one of the seven numbers): what the variance at fixed G4 is made of")
Vt, Vp = mean_se(S2["G4, t"]), mean_se(S2["G4, t, positions"])
say(f"E[Var(y | G4)]               = {pm(*V4)}")
say(f"E[Var(y | G4, t)]            = {pm(*Vt)}   (difference {V4[0] - Vt[0]:.4f}: the step t)")
say(f"E[Var(y | G4, t, positions)] = {pm(*Vp)}   (difference {Vt[0] - Vp[0]:.4f}: where M_(t-1) and S_(t-1) sit; "
    f"the rest: the values of the other inputs)")
for k in STEPS:
    line(f"positions, t = {k}", S2["G4, t, positions"], src["t"] == k, nat["t"] == k)

say("\n=== check (b): fresh states against natural states")
say("'pooled': fresh states of all groups against the independent natural sample;")
say("'paired': the natural state that defined a group against its own fresh states (exchangeable given the condition)")
f_nat = [mean_se(fn(nat)) for _, fn in FEATS]               # mean and standard error of each quantity
f_src = feats(src)
for name, (y, f) in out.items():
    full = name == "G4"
    say(f"\n-- fresh states drawn given {name}")
    if full:
        say(f"{'quantity':32s} {'natural':>11s} {'fresh':>11s} {'z pooled':>9s} {'z paired':>9s}")
    zs = []
    for j, (fname, _) in enumerate(FEATS):
        (a, sa), (b, sb), (dd, sd) = f_nat[j], mean_se(f[:, j]), mean_se(f_src[:, j] - f[:, j])
        zs.append([(a - b) / np.hypot(sa, sb), dd / sd if sd > 0 else 0.0])
        if full:
            say(f"{fname:32s} {a:11.5f} {b:11.5f} {zs[-1][0]:9.2f} {zs[-1][1]:9.2f}")
    zs = np.abs(np.array(zs))
    say(f"largest |z| over {len(FEATS)} quantities: pooled {zs[:, 0].max():.2f}, paired {zs[:, 1].max():.2f};  "
        f"number with |z| > 3: {int((zs > 3).sum())}")
    if full:
        say("share of each step t = 2..9 within each case, natural (source states) and fresh; z of the paired difference:")
        for c, cname in enumerate(CASES):
            sel = src["case"] == c
            row = [(f_src[sel, 7 + i].mean(), f[sel, 7 + i].mean(), mean_se(f_src[sel, 7 + i] - f[sel, 7 + i]))
                   for i in range(8)]
            say(f"  {cname:14s} natural " + " ".join(f"{a:.4f}" for a, b, m in row))
            say(f"  {'':14s} fresh   " + " ".join(f"{b:.4f}" for a, b, m in row))
            say(f"  {'':14s} z       " + " ".join(f"{m[0] / m[1]:6.2f}" for a, b, m in row))
        say("mean of y at each step t = 2..9:")
        say("  natural " + " ".join(f"{nat['y'][nat['t'] == k].mean():8.4f}" for k in STEPS))
        say("  fresh   " + " ".join(f"{f[:, 15 + i].sum() / f[:, 7 + i].sum():8.4f}" for i in range(8)))
        say("z of the paired difference (source - fresh) within deciles of a part of G4:")
        say("  t by S_(t-1)             " + z_by_decile(src["Sp"], f_src[:, 2] - f[:, 2]))
        say("  y by S_(t-1)             " + z_by_decile(src["Sp"], f_src[:, 0] - f[:, 0]))
        say("  y by M_(t-1) - S_(t-1)   " + z_by_decile(src["Mp"] - src["Sp"], f_src[:, 0] - f[:, 0]))
        say("  third largest by S_(t-1) " + z_by_decile(src["Sp"], f_src[:, 5] - f[:, 5]))

say("\n=== check (c): law of total variance,  Var(group means) - E[within]/K + E[within] = Var(y)")
say("=== check (d): E[(y_source - group mean)^2] * K/(K+1) = E[within]   (the source state is one more draw)")
for name, (y, f) in out.items():
    gm, s2 = y.mean(1), S2[name]
    q = (gm - gm.mean()) ** 2 + (1 - 1 / K) * s2             # per-group terms of the total variance
    between = gm.var(ddof=1) - s2.mean() / K
    dq = (src["y"] - gm) ** 2 * K / (K + 1)
    say(f"given {name:17s}: (c) between {between:.5f} + within {s2.mean():.5f} = {pm(*mean_se(q))}  against Var(y) = "
        f"{pm(*var_y)}  (z = {(q.mean() - var_y[0]) / np.hypot(mean_se(q)[1], var_y[1]):.2f})")
    say(f"{'':23s}  (d) from source states {pm(*mean_se(dq))}  against within {pm(*mean_se(s2))}  "
        f"(z of the paired difference = {mean_se(dq - s2)[0] / mean_se(dq - s2)[1]:.2f})")

say(f"\n[{time.time() - t0:.0f} s] done")
LOG.close()
