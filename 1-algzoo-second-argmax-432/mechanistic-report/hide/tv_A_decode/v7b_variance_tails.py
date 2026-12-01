"""v7b: why does 'share of the variance of c/M explained' on final states differ between samples (v7 part B: E1 0.69,
investigator's d8: 0.59)?  c/M has heavy tails: a small maximum M makes every other input large in units of M.
For several seeds (11 is the investigator's), quiet final states of 400,000 N(0,1) sequences, tables fitted on the first 75%:
variance explained on the test states by E1 = mean per (a_M, a_S), E3 = E1 + slope in S/M, E4 = per (a_M, a_S, a_T) + S/M, T+/M
  (i)  as the investigator defines it (each coordinate in units of its training variance, all test states);
  (ii) the same on the test states with M above its 5% quantile;
  (iii) a robust version: 1 - (median absolute residual / median absolute deviation from the training mean)^2.
Also the tail of |c|/M and the share of the residual sum of squares that comes from the 1% of test states with the smallest M.
Output: v7b_variance_tails.txt"""
from vcommon import *

out = Tee(__file__.replace(".py", ".txt"))
out("seed  n_test | (i) E1    E3    E4 | (ii) E1    E3    E4 | (iii) E1    E3    E4 | 5% quantile of M | |c|/M: median, 99%, 99.9%, max | share of E1 residual SS from the 1% smallest M")
for seed in (11, 707, 808, 909):
    x, h, st = quiet_final(400_000, seed)
    M, S, T3, aM, aS, aT = (st[k] for k in ("M", "S", "T", "aM", "aS", "aT"))
    B = len(x); tr = np.arange(B) < int(0.75 * B); te = ~tr; c = tape_coords(h) / M[:, None]; r = S / M; Tp = np.maximum(T3, 0) / M

    def classes(group, V):
        X = np.column_stack([np.ones(B)] + V); p = np.full(c.shape, np.nan)
        for g in np.unique(group):
            k = group == g
            if (k & tr).sum() >= 40: p[k] = X[k] @ np.linalg.lstsq(X[k & tr], c[k & tr], rcond=None)[0]
        return p

    g2, g3 = aM * 10 + aS, aM * 100 + aS * 10 + aT
    E1, E3 = classes(g2, []), classes(g2, [r]); E4 = classes(g3, [r, Tp]); fb = np.isnan(E4[:, 0]); E4[fb] = E3[fb]
    var, mu = c[tr].var(0), c[tr].mean(0); big = te & (M > np.quantile(M, 0.05))
    ev = lambda p, k: 1 - (((c - p)[k] ** 2).mean(0) / var).mean()
    rob = lambda p: 1 - ((np.median(np.abs(c - p)[te], 0) / np.median(np.abs(c - mu)[te], 0)) ** 2).mean()
    nrm = np.linalg.norm(c, axis=1); ss = (((c - E1) ** 2) / var).sum(1); small = te & (M < np.quantile(M[te], 0.01))
    out(f"{seed:4d} {te.sum():7d} | " + " ".join(f"{ev(p, te):6.3f}" for p in (E1, E3, E4)) + " | " + " ".join(f"{ev(p, big):6.3f}" for p in (E1, E3, E4)) + " | "
        + " ".join(f"{rob(p):6.3f}" for p in (E1, E3, E4)) + f" | {np.quantile(M, 0.05):.3f} | {np.median(nrm):.1f}, {np.quantile(nrm, .99):.1f}, {np.quantile(nrm, .999):.1f}, {nrm.max():.0f}"
        + f" | {ss[small].sum() / ss[te].sum():.3f}")
