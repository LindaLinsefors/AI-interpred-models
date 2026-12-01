"""v5: what the tape holds about single older inputs, the third, counts and the smallest input.  My own code, seed 505.
Quiet final states of 400,000 N(0,1) sequences; first 75% train (flexible decoders: first 60,000 of the selected), rest test.
Sources: T = tape (c/|c| + modulus and phase), R = rest, F = full state (as in v1_decode.py), and the TRUE summary
V3 = (a_M, a_S, a_T, S/M, T+/S), V3+T = V3 with the tape features, SM = the true S/M alone.   Flexible decoder = boosting.
A. depth of the input of age a below the runner-up, (S - max(x, 0))/M, on states where it is neither maximum nor runner-up.
   ATTACK (a conditioning that could make the result trivial): for a negative input the depth IS S/M, so the same is
   scored (i) from the true S/M alone and (ii) on the states where that input is positive.
B. near-tie flag 'input of age a within 0.1 M of S' (ROC AUC, flexible) for ages 2, 5, 9; rank of the input (ages 3, 7).
C. age of the third by a_T; counts; age of the last overtaken maximum; the smallest input.
Output: v5_per_age.txt"""
import time
from vcommon import *
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(400_000, 505)
B = len(x); ntr = int(0.75 * B); NF = 60_000
M, S, T3, aM, aS, aT, pM, pS = (st[k] for k in ("M", "S", "T", "aM", "aS", "aT", "pM", "pS"))
Tp = np.maximum(T3, 0); bef = aS > aM
c, r = tape_coords(h), rest_coords(h)
nc, nr, nh = (np.linalg.norm(a, axis=1, keepdims=True) for a in (c, r, h))
pol = lambda re, im, n: np.stack([np.hypot(re, im) / n[:, 0], np.arctan2(im, re)], 1)
X = {"T": np.hstack([c / nc] + [pol(c[:, 1 + 2 * j], c[:, 2 + 2 * j], nc) for j in range(3)]), "R": np.hstack([r / nr, pol(r[:, 2], r[:, 3], nr)]),
     "V3": np.stack([aM, aS, aT, S / M, Tp / S], 1).astype(float), "SM": (S / M)[:, None], "Tlin": c / nc}
X["F"] = np.hstack([h / nh, X["T"], X["R"], nc / nh, nr / nh]); X["V3+T"] = np.hstack([X["V3"], X["T"]])
out(f"quiet final states {B} (seed 505); train {ntr} (flexible: first {NF} of the selected), test {B - ntr}")


def score(src, y, kind, mask=None):
    idx = np.arange(B) if mask is None else np.flatnonzero(mask)
    tr, te = idx[idx < ntr][:NF], idx[idx >= ntr]
    if src == "Tlin":
        tr = idx[idx < ntr]; m = LinearRegression().fit(X[src][tr], y[tr])
    else:
        m = (HGR(max_iter=300, early_stopping=True, random_state=1) if kind == "reg" else HGC(max_iter=200, early_stopping=True, random_state=1)).fit(X[src][tr], y[tr])
    if kind == "reg": return 1 - ((y[te] - m.predict(X[src][te])) ** 2).mean() / y[te].var()
    if kind == "auc": return roc_auc_score(y[te], m.predict_proba(X[src][te])[:, 1])
    if kind == "pred": return m.predict(X[src][te])
    return (m.predict(X[src][te]) == y[te]).mean()


jobs = {}
for a in range(2, 10):
    xa = x[:, 9 - a]; other = (aM != a) & (aS != a); depth = (S - np.maximum(xa, 0)) / M
    for s in ("Tlin", "T", "R", "F", "V3", "V3+T", "SM"): jobs["depth", a, s] = (s, depth, "reg", other)
    for s in ("T", "V3", "V3+T"): jobs["depth+", a, s] = (s, depth, "reg", other & (xa > 0))
    if a in (2, 5, 9):
        for s in ("T", "R"): jobs["near", a, s] = (s, ((S - xa) / M < 0.1).astype(int), "auc", other)
    if a in (3, 7):
        for s in ("T", "R", "F"): jobs["rank", a, s] = (s, np.argsort(np.argsort(-x, 1), 1)[:, 9 - a].astype(float), "reg", None)
oth = np.ones(x.shape, bool); oth[np.arange(B), pS] = False
n25 = np.minimum(((np.abs(x - S[:, None]) < 0.25 * M[:, None]) & oth).sum(1), 3)
before = np.where(np.arange(10)[None] < pM[:, None], x, -np.inf)                 # inputs before the maximum
a_prev = 9 - before.argmax(1); has_prev = pM > 0
a_min, vmin = 9 - x.argmin(1), np.maximum(x.min(1) / M, -5)
for s in ("T", "R", "F"):
    jobs["aT", s] = (s, aT, "pred", None); jobs["n25", s] = (s, n25, "cls", None); jobs["a_prev", s] = (s, a_prev, "cls", ~bef & has_prev)
for s in ("T", "F", "V3"):
    jobs["a_min", s] = (s, a_min, "cls", None); jobs["vmin", s] = (s, vmin, "reg", None)
t0 = time.time()
res = dict(zip(jobs, Parallel(n_jobs=20)(delayed(score)(*v) for v in jobs.values())))
out(f"({len(jobs)} fits, {time.time() - t0:.0f} s)")

out("\nA. depth (S - max(x,0))/M of the input of age a, states where it is neither maximum nor runner-up; R2 on test")
out("   age | all such states:  T linear  T flex  R flex  F flex  V3 flex  V3+T flex  true S/M alone | input positive only:  share   T flex  V3 flex  V3+T flex")
for a in range(2, 10):
    other = (aM != a) & (aS != a)
    out(f"   {a:3d} | {'':17s}" + "".join(f"{res['depth', a, s]:8.3f}" for s in ("Tlin", "T", "R", "F")) + f"{res['depth', a, 'V3']:9.3f}{res['depth', a, 'V3+T']:11.3f}{res['depth', a, 'SM']:16.3f} |"
        f"{'':22s}{(x[:, 9 - a] > 0)[other].mean():5.3f}" + f"{res['depth+', a, 'T']:9.3f}{res['depth+', a, 'V3']:9.3f}{res['depth+', a, 'V3+T']:11.3f}")

out("\nB. near-tie flag (ROC AUC, flexible):  " + ";  ".join(f"age {a}: tape {res['near', a, 'T']:.3f}, rest {res['near', a, 'R']:.3f}" for a in (2, 5, 9)))
out("   rank of the input among the ten (R2, flexible):  " + ";  ".join(f"age {a}: tape {res['rank', a, 'T']:.3f}, rest {res['rank', a, 'R']:.3f}, full {res['rank', a, 'F']:.3f}" for a in (3, 7)))

out("\nC. age of the third (flexible, 10 classes): accuracy by a_T   [tape | rest | full]   majority %.3f" % (np.bincount(aT[ntr:]).max() / (B - ntr)))
y = aT[ntr:]
out("   all: " + " | ".join(f"{np.mean(res['aT', s] == y):.3f}" for s in "TRF"))
for a in range(10):
    out(f"   a_T = {a} (n {np.sum(y == a):5d}): " + " | ".join(f"{np.mean((res['aT', s] == y)[y == a]):.3f}" for s in "TRF"))
maj = lambda v, k=None: np.bincount(v[ntr:] if k is None else v[ntr:][k[ntr:]]).max() / ((B - ntr) if k is None else k[ntr:].sum())
out(f"   number of other inputs within 0.25 M of S (0/1/2/3+): tape {res['n25', 'T']:.3f}, rest {res['n25', 'R']:.3f}, full {res['n25', 'F']:.3f} (majority {maj(n25):.3f})")
k = ~bef & has_prev
out(f"   age of the last overtaken maximum, S after M (test n {k[ntr:].sum()}): tape {res['a_prev', 'T']:.3f}, rest {res['a_prev', 'R']:.3f}, full {res['a_prev', 'F']:.3f} (majority {maj(a_prev, k):.3f})")
out(f"   smallest input, its age: tape {res['a_min', 'T']:.3f}, full {res['a_min', 'F']:.3f}, true summary V3 {res['a_min', 'V3']:.3f} (majority {maj(a_min):.3f})")
out(f"   smallest input, its value min/M (clipped at -5), R2: tape {res['vmin', 'T']:.3f}, full {res['vmin', 'F']:.3f}, true summary V3 {res['vmin', 'V3']:.3f}")
