"""v9: is the tape a PRIVILEGED place for the runner-up's age, and what do the counts add?  My own code, seed 1001.
Quiet final states of 400,000 N(0,1) sequences; first 75% train, rest test.  Every source is divided by its own norm.
A. SPECIFICITY CONTROL (could have failed).  Accuracy for a_S (8 classes) of a linear decoder (logistic regression, C = 10)
   and of a flexible one (boosting, 100,000 train) from
       the 7 tape coordinates | the 9 rest numbers | the rest's 6 mode coordinates |
       20 random 7-dimensional linear views of the 13 non-pulse units (Gaussian matrices) | 20 random sets of 7 of those units |
       the 4 comparators | the 9 wave units | all 13 non-pulse units.
   If random 7-dimensional views did as well as the tape, 'the tape stores a_S' would say nothing about the tape.
B. the linear and the flexible tape decoder of a_S split by the 56 cells (a_M, a_S).
C. which piece of the scores has the runner-up on top among the entries of age >= 2: tape piece, rest piece, full score.
D. COUNTS against a reference that knows only the true V = (a_M, a_S, S/M): number of other inputs within 0.10 M of S,
   number of records, age of the last overtaken maximum (S after M).  Boosting, 60,000 train.  If the tape does not beat V,
   it holds nothing about the count beyond what V implies; V+T against V says whether the tape adds to V.
Output: v9_specificity.txt"""
import time
from vcommon import *
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(400_000, 1001)
B = len(x); ntr = int(0.75 * B); NF = 100_000
M, S, T3, aM, aS, aT, pM, pS = (st[k] for k in ("M", "S", "T", "aM", "aS", "aT", "pM", "pS"))
bef = aS > aM; ho = h[:, ORD]; c, r = tape_coords(h), rest_coords(h)
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-300)
rng = np.random.default_rng(1)
out(f"quiet final states {B} of 400000 (seed 1001); train {ntr}, test {B - ntr}; majority class of a_S {np.bincount(aS[ntr:]).max() / (B - ntr):.3f}")


def lin_acc(X):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=400)).fit(X[:ntr], aS[:ntr])
    return m.predict(X[ntr:]) == aS[ntr:]


def flex_acc(X):
    return HGC(max_iter=200, early_stopping=True, random_state=1).fit(X[:NF], aS[:NF]).predict(X[ntr:]) == aS[ntr:]


comp_i, wave_i = [ORD.index(u) for u in (1, 6, 7, 8)], [ORD.index(u) for u in (0, 2, 3, 10, 11, 12, 13, 14, 15)]
named = {"tape, 7 coordinates": c, "rest, 9 numbers": r, "rest, its 6 mode coordinates": r[:, :6], "comparators 1,6,7,8 (4 units)": ho[:, comp_i],
         "wave units (9 units)": ho[:, wave_i], "all 13 non-pulse units": ho, "all 16 units": h}
rand_proj = [ho @ rng.standard_normal((13, 7)) for _ in range(20)]
rand_units = [ho[:, rng.choice(13, 7, replace=False)] for _ in range(20)]
t0 = time.time()
jobs = [delayed(lin_acc)(unit(X)) for X in list(named.values()) + rand_proj + rand_units]
jobs += [delayed(flex_acc)(unit(X)) for X in list(named.values())[:3] + rand_proj[:6] + rand_units[:6]]
res = Parallel(n_jobs=20)(jobs)
nn = len(named); L = [v.mean() for v in res[:nn + 40]]; Fx = [v.mean() for v in res[nn + 40:]]
out(f"\nA. accuracy for a_S, linear | flexible   ({len(jobs)} fits, {time.time() - t0:.0f} s)")
for i, nm in enumerate(named):
    out(f"   {nm:34s} {L[i]:.3f} | " + (f"{Fx[i]:.3f}" if i < 3 else "  -"))
q = lambda v: f"min {np.min(v):.3f}, median {np.median(v):.3f}, max {np.max(v):.3f}"
out(f"   20 random 7-dim views of the 13 units:  linear {q(L[nn:nn + 20])} | flexible (6 of them) {q(Fx[3:9])}")
out(f"   20 random sets of 7 of the 13 units:    linear {q(L[nn + 20:])} | flexible (6 of them) {q(Fx[9:15])}")

out("\nB. tape decoders of a_S by cell (a_M, a_S), test states: accuracy linear / flexible; rows a_M = 2..9, columns a_S = 2..9")
okl = res[0]; okf = res[nn + 40]; am, as_ = aM[ntr:], aS[ntr:]
for a in range(2, 10):
    out(f"   a_M = {a}: " + "  ".join("    -      " if b == a else f"{okl[(am == a) & (as_ == b)].mean():.2f}/{okf[(am == a) & (as_ == b)].mean():.2f}" for b in range(2, 10)))
d = as_ - am
out("   by a_S - a_M (negative: the runner-up arrived after the maximum): " + "  ".join(f"{k:+d}: {okl[d == k].mean():.2f}/{okf[d == k].mean():.2f}" for k in (-7, -4, -2, -1, 1, 2, 4, 7)))
cells = [(okl[(am == a) & (as_ == b)].mean(), okf[(am == a) & (as_ == b)].mean(), a, b) for a in range(2, 10) for b in range(2, 10) if a != b]
out("   worst five cells (linear): " + "; ".join(f"(a_M {a}, a_S {b}) {l:.2f}/{f:.2f}" for l, f, a, b in sorted(cells)[:5]))
out(f"   flexible decoder: worst cell {min(f for _, f, _, _ in cells):.2f}, median cell {np.median([f for _, f, _, _ in cells]):.2f}")

out("\nC. top entry among the eight entries of age >= 2 (all quiet final states)")
Uo = U[:, ORD]; s_tape = tape13(c) @ Uo.T; s_full = h @ U.T; s_rest = s_full - s_tape
for nm, s in (("tape piece", s_tape), ("rest piece", s_rest), ("full score", s_full)):
    top = s[:, :8].argmax(1); low = s[:, :8].argmin(1)
    out(f"   {nm:11s}: top = runner-up {np.mean(top == pS):.3f} | top = maximum {np.mean(top == pM):.3f} | lowest = maximum {np.mean(low == pM):.3f} | "
        f"entry at the runner-up minus the mean of the eight, in units of M: median {np.median((s[np.arange(B), pS] - s[:, :8].mean(1)) / M):.1f}, "
        f"quartiles {np.round(np.quantile((s[np.arange(B), pS] - s[:, :8].mean(1)) / M, [.25, .75]), 1)}")

out("\nD. counts: boosting (60,000 train), test accuracy from the tape (T), from the true V = (a_M, a_S, S/M), from V and T together")
pol = np.hstack([np.stack([np.hypot(c[:, 1 + 2 * j], c[:, 2 + 2 * j]) / np.linalg.norm(c, axis=1), np.arctan2(c[:, 2 + 2 * j], c[:, 1 + 2 * j])], 1) for j in range(3)])
FT = np.hstack([unit(c), pol]); V = np.stack([aM, aS, S / M], 1).astype(float)
oth = np.ones(x.shape, bool); oth[np.arange(B), pS] = False
n10 = np.minimum(((np.abs(x - S[:, None]) < 0.10 * M[:, None]) & oth).sum(1), 2)
n10b = oth.copy(); n10b[np.arange(B), pM] = False                                   # the same without the maximum
n10b = np.minimum(((np.abs(x - S[:, None]) < 0.10 * M[:, None]) & n10b).sum(1), 2)
nrec = np.minimum((x >= np.maximum.accumulate(x, 1)).sum(1), 4)
before = np.where(np.arange(10)[None] < pM[:, None], x, -np.inf); a_prev = 9 - before.argmax(1)
tasks = {"other inputs within 0.10 M of S (0/1/2+)": (n10, None), "the same, maximum not counted": (n10b, None), "number of records (1..4+)": (nrec, None),
         "age of the last overtaken maximum, S after M": (a_prev, ~bef & (pM > 0))}


def cnt(X, y, mask):
    i = np.arange(B) if mask is None else np.flatnonzero(mask); a, b = i[i < ntr][:60_000], i[i >= ntr]
    return (HGC(max_iter=200, early_stopping=True, random_state=1).fit(X[a], y[a]).predict(X[b]) == y[b]).mean(), np.bincount(y[b]).max() / len(b)


t0 = time.time()
rs = Parallel(n_jobs=12)(delayed(cnt)(X, y, k) for y, k in tasks.values() for X in (FT, V, np.hstack([V, FT])))
for i, nm in enumerate(tasks):
    out(f"   {nm:46s} majority {rs[3 * i][1]:.3f} | tape {rs[3 * i][0]:.3f} | true V {rs[3 * i + 1][0]:.3f} | V and tape {rs[3 * i + 2][0]:.3f}")
out(f"   ({time.time() - t0:.0f} s)")
