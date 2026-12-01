"""v2: how the ages sit in the tape coordinates, my own code, seed 202.  Quiet final states of 400,000 N(0,1) sequences.
For a complex coordinate z_m with eigenvalue angle w_m and an age a:   u = z_m / |z_m|,
    lock(m, a)  = | mean of u e^{-i w_m a} |        (1 = the phase is w_m a + one constant)
    R(a)        = | mean of u over the states of age a |   (1 = one phase per age)
A. lock for a = a_S, a_M, min(a_M, a_S), max(a_M, a_S), a_T; all states and by order of arrival.
B. the short coordinate against a_S: R(a), mean phase minus w a, median |z|/M, by order of arrival; nearest-mean-phase decoder.
C. CONTROL (could have failed): the rotation rate that maximises the lock, scanned over 0..180 deg in steps of 0.5 deg.
   The claim 'the phase is 43.0 deg x a_S + const' needs the maximum near 43 deg.
D. alt: P(sign zeta_alt = (-1)^a).
E. kNN decoders (k = 25, 100,000 train) of a_S, a_M and the pair from subsets of the coordinates, each subset / its own norm.
Output: v2_geometry.txt"""
from vcommon import *
from joblib import Parallel, delayed
from scipy.stats import mode as smode
from sklearn.neighbors import NearestNeighbors

out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(400_000, 202)
M, aM, aS, aT = (st[k] for k in ("M", "aM", "aS", "aT"))
B = len(x); ntr = int(0.75 * B); bef = aS > aM; c = tape_coords(h)
z = {"short": c[:, 1] + 1j * c[:, 2], "h2": c[:, 3] + 1j * c[:, 4], "h3": c[:, 5] + 1j * c[:, 6], "alt": c[:, 0].astype(complex), "clock (rest)": mode(h, "clock")}
W = {n: (np.pi if n == "alt" else np.angle(LAM[n.split()[0]])) for n in z}
ages = {"a_S": aS, "a_M": aM, "min": np.minimum(aM, aS), "max": np.maximum(aM, aS), "a_T": aT}
sel = {"all": np.ones(B, bool), "S before M": bef, "S after M": ~bef}
unit = lambda v: v / np.abs(v)
lock = lambda n, a, k, w=None: np.abs((unit(z[n]) * np.exp(-1j * (W[n] if w is None else w) * a))[k].mean())
out(f"quiet final states {B} (seed 202); S before M {bef.mean():.3f}")

out("\nA. lock(m, a)")
for sn, k in sel.items():
    out(f"  {sn:11s} {'':12s}" + "".join(f"{a:>8s}" for a in ages))
    for n in z:
        out(f"  {'':11s} {n:12s}" + "".join(f"{lock(n, a, k):8.3f}" for a in ages.values()))

out("\nB. short coordinate against a_S, by order of arrival")
w = W["short"]
for sn, k in list(sel.items())[1:]:
    al = np.unique(aS[k]); mu = [unit(z["short"])[k & (aS == a)].mean() for a in al]
    out(f"  {sn}: a_S         " + " ".join(f"{a:6d}" for a in al))
    out(f"  {'':10s} R(a)       " + " ".join(f"{abs(v):6.2f}" for v in mu))
    out(f"  {'':10s} phase - w a " + " ".join(f"{np.degrees(np.angle(v * np.exp(-1j * w * a))):6.0f}" for a, v in zip(al, mu)))
    med = np.array([np.median((np.abs(z['short']) / M)[k & (aS == a)]) for a in al])
    out(f"  {'':10s} med |z|/M   " + " ".join(f"{v:6.2f}" for v in med) + f"   ratio per step: {np.round(med[1:] / med[:-1], 2)}  (|lambda_short| = {abs(LAM['short']):.3f})")
tr, te = np.arange(B) < ntr, np.arange(B) >= ntr
for n in ("short", "h2", "h3"):
    al = np.unique(aS); mu = np.array([unit(unit(z[n])[tr & (aS == a)].mean()) for a in al])
    pred = al[np.real(unit(z[n])[te, None] * np.conj(mu)[None]).argmax(1)]
    out(f"  nearest-mean-phase decoder of a_S from the phase of {n} alone: accuracy {np.mean(pred == aS[te]):.3f} (majority {np.bincount(aS[te]).max() / te.sum():.3f})")

out("\nC. CONTROL: rate (deg per step) that maximises the lock, and the lock there / at the mode's own eigenvalue angle")
grid = np.radians(np.arange(0, 180.01, 0.5))
for n, an in (("short", "a_S"), ("h3", "min"), ("h2", "min"), ("clock (rest)", "a_M")):
    a = ages[an]; u = unit(z[n])
    cnt = np.array([u[a == k].sum() for k in range(10)])              # sum of phasors per age, so the scan is cheap
    L = np.abs((cnt[None] * np.exp(-1j * grid[:, None] * np.arange(10)[None])).sum(1)) / B
    out(f"  {n:12s} vs {an:4s}: best rate {np.degrees(grid[L.argmax()]):6.1f} deg, lock {L.max():.3f};  own angle {np.degrees(W[n]):6.2f} deg, lock {lock(n, a, sel['all']):.3f};"
        f"  lock at rate 0: {L[0]:.3f}")

out("\nD. alt:  P(sign zeta_alt = (-1)^a)   all | S before M | S after M")
for an, a in ages.items():
    par = ((-1.0) ** a) * np.sign(c[:, 0]) > 0
    out(f"  {an:5s} " + " | ".join(f"{max(par[k].mean(), 1 - par[k].mean()):.3f}" for k in sel.values()))

out("\nE. kNN (k = 25, train 100000, test %d) on subsets, each divided by its own norm: accuracy for a_S, a_M, (a_M, a_S)" % (B - ntr))
cols = {"alt": [0], "short": [1, 2], "h2": [3, 4], "h3": [5, 6]}
tg = {"a_S": aS, "a_M": aM, "(a_M,a_S)": aM * 10 + aS}
subsets = [("short",), ("h2",), ("h3",), ("short", "h3"), ("short", "h2"), ("h2", "h3"), ("short", "alt"), ("h2", "h3", "alt"), ("short", "h3", "alt"),
           ("short", "h2", "alt"), ("short", "h2", "h3"), ("alt", "short", "h2", "h3")]


def knn(sub):
    X = c[:, sum((cols[m] for m in sub), [])]; X = X / np.linalg.norm(X, axis=1, keepdims=True)
    idx = NearestNeighbors(n_neighbors=25).fit(X[:100_000]).kneighbors(X[ntr:], return_distance=False)
    return [np.mean(smode(y[:100_000][idx], axis=1).mode.ravel() == y[ntr:]) for y in tg.values()]


out(f"  {'coordinates':24s}" + "".join(f"{k:>12s}" for k in tg))
out(f"  {'majority class':24s}" + "".join(f"{np.unique(y[ntr:], return_counts=True)[1].max() / (B - ntr):12.3f}" for y in tg.values()))
sg = np.sign(c[:, 0])                                                  # alt alone = its sign: the most frequent class for each sign
by_sign = lambda y: sum((y[ntr:][sg[ntr:] == s] == np.bincount(y[:ntr][sg[:ntr] == s]).argmax()).sum() for s in (-1, 1)) / (B - ntr)
out(f"  {'alt (sign only)':24s}" + "".join(f"{by_sign(y):12.3f}" for y in tg.values()))
for s, r in zip(subsets, Parallel(n_jobs=12)(delayed(knn)(s) for s in subsets)):
    out(f"  {' + '.join(s):24s}" + "".join(f"{v:12.3f}" for v in r))
