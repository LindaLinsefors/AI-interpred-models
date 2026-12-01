"""v1c: (C) ATTACK on 'the rest lacks a_S', and (D) the values M, S from the tape and from the rest.  My own code.
Quiet final states of 400,000 N(0,1) sequences, seed 101 (the same states as v1_decode.py); first 75% train, rest test.
Sources: T = 7 tape coordinates / own norm (+ modulus and phase of the complex ones), R = 9 rest coordinates / own norm
(+ modulus and phase of the clock).
C. Stronger decoders of a_S from the rest than the investigator's (boosting on 100,000 states): kNN, a two-layer MLP and
   boosting on all 184,745 training states.  Reference: what a_S can be guessed from the TRUE a_M alone, and from the true
   (a_M, S/M) (boosting) - quantities the rest is known to hold.  If the rest's score is not above these references,
   the rest holds nothing about a_S beyond a_M and S/M.
D. Values from RAW coordinates: a multiple of the source's norm; a homogeneous flexible decoder |source| g(source/|source|);
   per class (a_M, a_S) least squares without intercept; S/M per class, affine in c/|c|.
Output: v1c_rest_values.txt"""
import time
from vcommon import *
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(400_000, 101)
B = len(x); ntr = int(0.75 * B); NF = 100_000
M, S, aM, aS = (st[k] for k in ("M", "S", "aM", "aS"))
c, r = tape_coords(h), rest_coords(h)
nc, nr = (np.linalg.norm(a, axis=1, keepdims=True) for a in (c, r))
pol = lambda re, im, n: np.stack([np.hypot(re, im) / n[:, 0], np.arctan2(im, re)], 1)
FT = np.hstack([c / nc] + [pol(c[:, 1 + 2 * j], c[:, 2 + 2 * j], nc) for j in range(3)])
FR = np.hstack([r / nr, pol(r[:, 2], r[:, 3], nr)])
out(f"quiet final states {B} (seed 101); train {ntr}, test {B - ntr}; majority class of a_S on test {np.bincount(aS[ntr:]).max() / (B - ntr):.3f}")

out("\nC. accuracy for a_S (8 classes) on the test states")
std = lambda F: StandardScaler().fit(F[:ntr]).transform(F)
V1, V2 = aM[:, None].astype(float), np.stack([aM, S / M], 1)
jobs = {("rest", "kNN k=25, 100k train"): (std(FR), KNeighborsClassifier(25), NF),
        ("rest", "MLP 128-128, all train"): (std(FR), MLPClassifier((128, 128), max_iter=40, early_stopping=True, random_state=0), ntr),
        ("rest", "boosting 300 it., all train"): (FR, HGC(max_iter=300, early_stopping=False, random_state=2), ntr),
        ("tape", "kNN k=25, 100k train"): (std(FT), KNeighborsClassifier(25), NF),
        ("tape", "MLP 128-128, all train"): (std(FT), MLPClassifier((128, 128), max_iter=40, early_stopping=True, random_state=0), ntr),
        ("tape", "boosting 300 it., all train"): (FT, HGC(max_iter=300, early_stopping=False, random_state=2), ntr),
        ("true a_M alone", "boosting"): (V1, HGC(max_iter=100, random_state=2), NF),
        ("true (a_M, S/M)", "boosting"): (V2, HGC(max_iter=200, random_state=2), NF),
        ("rest + true a_M", "boosting 300 it., all train"): (np.hstack([FR, V1]), HGC(max_iter=300, early_stopping=False, random_state=2), ntr)}
fit = lambda X, m, n: (m.fit(X[:n], aS[:n]).predict(X[ntr:]) == aS[ntr:])
t0 = time.time()
hits = dict(zip(jobs, Parallel(n_jobs=9)(delayed(fit)(*v) for v in jobs.values())))
bef = (aS > aM)[ntr:]
for (src, dec), ok in hits.items():
    out(f"   {src:18s} {dec:28s} {ok.mean():.3f}   (S before M {ok[bef].mean():.3f}, S after M {ok[~bef].mean():.3f})")
out(f"   ({time.time() - t0:.0f} s)")

out("\nD. values from raw coordinates, R2 on the test states")
r2 = lambda y, p: 1 - ((y - p)[ntr:] ** 2).mean() / y[ntr:].var()


def homog(F, n, y):
    g = HGR(max_iter=300, early_stopping=True, random_state=1).fit(F[:NF], (y / n)[:NF])
    return r2(y, n * g.predict(F))


def per_class(X, y):
    p = np.full(B, np.nan); g = aM * 10 + aS
    for k in np.unique(g):
        i = np.flatnonzero(g == k); t = i[i < ntr]
        p[i] = X[i] @ np.linalg.lstsq(X[t], y[t], rcond=None)[0]
    return p


hv = Parallel(n_jobs=4)(delayed(homog)(F, n[:, 0], y) for y in (M, S) for F, n in ((FT, nc), (FR, nr)))
for i, (nm, y) in enumerate((("M", M), ("S", S))):
    nt, nrm = nc[:, 0], nr[:, 0]
    kt, kr = (nt[:ntr] @ y[:ntr]) / (nt[:ntr] @ nt[:ntr]), (nrm[:ntr] @ y[:ntr]) / (nrm[:ntr] @ nrm[:ntr])
    out(f"   {nm}: multiple of the norm: tape {r2(y, kt * nt):.3f}, rest {r2(y, kr * nrm):.3f} | homogeneous flexible: tape {hv[2 * i]:.3f}, rest {hv[2 * i + 1]:.3f}"
        f" | per class (a_M, a_S) linear: tape {r2(y, per_class(c, y)):.3f}, rest {r2(y, per_class(r, y)):.3f}")
p = per_class(np.hstack([np.ones((B, 1)), c / nc]), S / M)
out(f"   S/M per class, affine in the tape direction c/|c|: R2 {r2(S / M, p):.3f}, median abs. error {np.median(np.abs(S / M - p)[ntr:]):.3f}, sd of S/M {(S / M)[ntr:].std():.3f}")
