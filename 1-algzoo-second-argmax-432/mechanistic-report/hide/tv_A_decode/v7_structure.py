"""v7: simpler forms of the lookup table, tables fitted on final states only, and matched real donors.  My own code, seed 707.
300,000 N(0,1) sequences, quiet states of t = 3..9 pooled; fitted on the states of the first 225,000 sequences, scored on the rest.
A. c/M (7 tape coordinates over the maximum) modelled as
     E3     A(a_M, a_S) + B(a_M, a_S) S/M                                   one pair of 7-vectors per pair of ages
     ADD    A1(a_M) + A2(a_S) + (B1(a_M) + B2(a_S)) S/M                     a sum of one mark per top input
     ADD2   ADD fitted separately for 'S before M' and 'S after M'
     FREE2  z_m/M = lam_m^a_S (u_m + u'_m S/M) + lam_m^a_M (v_m + v'_m S/M), per order   two marks that only turn and decay
   Scores: variance explained on test states; final accuracy and agreement with the untouched run after replacing the
   tape at step t and continuing the run.
B. E1, E3, E4 fitted and scored on FINAL states only (the investigator's d8): variance explained.
C. Real donor tapes at t = 9 (scaled by M_rec/M_don), donor matched on more and more named quantities: answer = runner-up.
Output: v7_structure.txt"""
from vcommon import *

out = Tee(__file__.replace(".py", ".txt"))
n, ntr = 300_000, 225_000
x, H, seq, step, st, hq = pooled(n, 707)
M, S, T3, aM, aS, aT, pS = (st[k] for k in ("M", "S", "T", "aM", "aS", "aT", "pS"))
truth, base = second_argmax(x), answer(H[:, 9])
c = tape_coords(hq) / M[:, None]; tr = seq < ntr; te = ~tr; r = S / M; Tp = np.maximum(T3, 0) / M; bef = aS > aM
out(f"{n} sequences (seed 707); quiet states t = 3..9: {len(seq)}, train {tr.sum()}, test {te.sum()}")


def lsq(X, Y, mask, fit=tr):
    """least squares on the training states of `mask`; prediction for all states of `mask`, zero elsewhere."""
    p = np.zeros(Y.shape, Y.dtype); p[mask] = X[mask] @ np.linalg.lstsq(X[mask & fit], Y[mask & fit], rcond=None)[0]
    return p


def classes(group, V, fit=tr, sel=None):
    """per-class least squares of c on [1, V]; NaN for classes with fewer than 40 fitting states."""
    Xv = np.column_stack([np.ones(len(c))] + V); p = np.full(c.shape, np.nan); sel = np.ones(len(c), bool) if sel is None else sel
    for g in np.unique(group[sel]):
        k = sel & (group == g)
        if (k & fit).sum() >= 40: p[k] = Xv[k] @ np.linalg.lstsq(Xv[k & fit], c[k & fit], rcond=None)[0]
    return p


g2, g3 = aM * 10 + aS, aM * 100 + aS * 10 + aT
oh = lambda a: (a[:, None] == np.arange(2, 10)).astype(float)
Xadd = np.hstack([oh(aM), oh(aS), oh(aM) * r[:, None], oh(aS) * r[:, None]]); every = np.ones(len(seq), bool)
FREE2 = np.zeros_like(c)
for j, nm in enumerate(TAPE):
    lam = LAM[nm]; Xf = np.stack([lam ** aS, lam ** aM, r * lam ** aS, r * lam ** aM], 1)
    if nm == "alt":
        FREE2[:, 0] = lsq(Xf.real, c[:, 0], bef) + lsq(Xf.real, c[:, 0], ~bef)
    else:
        zz = c[:, 2 * j - 1] + 1j * c[:, 2 * j]; p = lsq(Xf, zz, bef) + lsq(Xf, zz, ~bef)
        FREE2[:, 2 * j - 1], FREE2[:, 2 * j] = p.real, p.imag
models = {"E3": classes(g2, [r]), "ADD": lsq(Xadd, c, every), "ADD2 (per order)": lsq(Xadd, c, bef) + lsq(Xadd, c, ~bef), "FREE2 (per order)": FREE2}
var = c[tr].var(0); ev = lambda p, k: 1 - (((c - p)[k] ** 2).mean(0) / var).mean()


def final(p, k, t):
    hn = set_tape(hq[k], p[k] * M[k, None])
    return answer(hn) if t == 9 else answer(run(x[seq[k], t + 1:], h0=hn)[:, -1])


out("\nA. variance explained (test) | final answer = true second argmax for t = 3..9 | agreement with the untouched run for t = 3..9")
ks = [np.flatnonzero(te & (step == t)) for t in range(3, 10)]
out(f"   {'untouched':20s} {'':6s} | " + " ".join(f"{np.mean(base[seq[k]] == truth[seq[k]]):.3f}" for k in ks))
for nm, p in models.items():
    a = [final(p, k, t) for k, t in zip(ks, range(3, 10))]
    out(f"   {nm:20s} {ev(p, te):6.3f} | " + " ".join(f"{np.mean(v == truth[seq[k]]):.3f}" for v, k in zip(a, ks)) + " | " + " ".join(f"{np.mean(v == base[seq[k]]):.3f}" for v, k in zip(a, ks)))

out("\nB. tables fitted on FINAL states only (t = 9; train %d, test %d): variance of c/M explained on the final test states" % ((tr & (step == 9)).sum(), (te & (step == 9)).sum()))
f9 = step == 9; var9 = c[tr & f9].var(0); ev9 = lambda p: 1 - (((c - p)[te & f9] ** 2).mean(0) / var9).mean()
E1, E3 = classes(g2, [], sel=f9), classes(g2, [r], sel=f9)
E4 = classes(g3, [r, Tp], sel=f9); fb = np.isnan(E4[:, 0]) & f9; E4[fb] = E3[fb]
out(f"   E1 (a_M,a_S) {ev9(E1):.3f} | E3 + S/M {ev9(E3):.3f} | E4 (a_M,a_S,a_T) + S/M, T+/M {ev9(E4):.3f} (fallback to E3 in {fb[te & f9].mean():.3f} of the test states)")

out("\nC. real donor tapes at t = 9 (all quiet final states of the 300,000 sequences): answer = recipient's runner-up | unit < -0.01 M")
k9 = np.flatnonzero(f9); rng = np.random.default_rng(11); h9, c9, M9 = hq[k9], c[k9], M[k9]
b5 = lambda v: np.minimum((5 * v).astype(int), 4); gap = (S - np.maximum(T3, 0)) / M


def neighbour(group, key):
    """for each state the next state in the order of `key` within its group (the previous one for the last of a group)."""
    o = np.lexsort((key, group)); g = group[o]; nxt = np.r_[g[1:] == g[:-1], False]; prv = np.r_[False, g[1:] == g[:-1]]
    d = np.empty(len(o), int); d[o] = np.where(nxt, np.roll(o, -1), np.roll(o, 1)); ok = np.empty(len(o), bool); ok[o] = nxt | prv
    return d, ok


out(f"   untouched: {np.mean(answer(h9) == pS[k9]):.3f}")
for nm, grp, key in (("same (a_M, a_S), random", g2[k9], rng.random(len(k9))), ("same (a_M, a_S, a_T), random", g3[k9], rng.random(len(k9))),
                     ("same (a_M, a_S, a_T), nearest (S-T+)/M", g3[k9], gap[k9]), ("same (a_M, a_S, a_T), S/M in 5 bins, nearest (S-T+)/M", g3[k9] * 10 + b5(r[k9]), gap[k9]),
                     ("same (a_M, a_S, a_T), (S-T+)/M in 5 bins, nearest S/M", g3[k9] * 10 + b5(gap[k9]), r[k9])):
    d, ok = neighbour(grp, key); hn = set_tape(h9, c9[d] * M9[:, None])
    out(f"   {nm:56s} n {ok.sum():6d} | {np.mean((answer(hn) == pS[k9])[ok]):.3f} | {np.mean((hn.min(1) < -0.01 * M9)[ok]):.3f}")
p3 = models["E3"][k9]; hn = set_tape(h9, p3 * M9[:, None])
out(f"   for comparison, table E3 (pooled fit) on the same states: {np.mean(answer(hn) == pS[k9]):.3f}   (includes training states)")

out("\nD. values GIVEN the class (a_M, a_S): per-class least squares (no intercept) of M and S on the 7 raw tape coordinates / the 9 raw")
out("   rest coordinates, classes pooled over t = 3..9 as the investigator did; R2 on the test states, all steps and per step t = 3..9")
craw, rraw = c * M[:, None], rest_coords(hq)


def per_class(Xr, y):
    p = np.full(len(y), np.nan)
    for g in np.unique(g2):
        k = g2 == g
        if (k & tr).sum() >= 40: p[k] = Xr[k] @ np.linalg.lstsq(Xr[k & tr], y[k & tr], rcond=None)[0]
    return p


r2 = lambda y, p, k: 1 - ((y - p)[k] ** 2).mean() / y[k].var()
for nm, y in (("M", M), ("S", S)):
    for sn, Xr in (("tape", craw), ("rest", rraw)):
        p = per_class(Xr, y)
        out(f"   {nm} from the {sn}: all {r2(y, p, te):.3f} | " + " ".join(f"{r2(y, p, te & (step == t)):.3f}" for t in range(3, 10)))
p = per_class(np.column_stack([np.ones(len(c)), c / np.linalg.norm(c, axis=1, keepdims=True)]), r)
out(f"   S/M, affine in c/|c|: all {r2(r, p, te):.3f} | " + " ".join(f"{r2(r, p, te & (step == t)):.3f}" for t in range(3, 10)) + f" | median abs. error {np.median(np.abs(r - p)[te]):.3f}")
