"""v1d: how much of a_S does the REST hold?  A larger, longer-trained MLP than in v1c (which had not converged).
Quiet final states of 400,000 N(0,1) sequences, seed 101; first 75% train, rest test.
Features: the 9 rest coordinates / their norm, clock modulus, cos and sin of the clock phase.  Same recipe for the tape
(7 coordinates / norm, modulus, cos and sin of the phase of each complex coordinate) as a reference.
Split of the rest: only the five mode coordinates of the 13 non-pulse units (level, runner, clock, trans, echo: 6 numbers),
and only the three pulse units.
Output: v1d_rest_mlp.txt"""
import time
import warnings
from vcommon import *
from joblib import Parallel, delayed
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(400_000, 101)
B = len(x); ntr = int(0.75 * B); aS, aM = st["aS"], st["aM"]
c, r = tape_coords(h), rest_coords(h)
unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
cs = lambda re, im, n: np.stack([np.hypot(re, im) / n, re / np.hypot(re, im), im / np.hypot(re, im)], 1)
nr, nc = np.linalg.norm(r, axis=1), np.linalg.norm(c, axis=1)
F = {"rest (9 numbers)": np.hstack([unit(r), cs(r[:, 2], r[:, 3], nr)]),
     "rest, modes only (6)": np.hstack([unit(r[:, :6]), cs(r[:, 2], r[:, 3], np.linalg.norm(r[:, :6], axis=1))]),
     "rest, pulse units only (3)": r[:, 6:] / np.maximum(np.linalg.norm(r[:, 6:], axis=1, keepdims=True), 1e-12),
     "tape (7 numbers)": np.hstack([unit(c)] + [cs(c[:, 1 + 2 * j], c[:, 2 + 2 * j], nc) for j in range(3)])}


def fit(X):
    X = StandardScaler().fit(X[:ntr]).transform(X)
    m = MLPClassifier((256, 256), batch_size=1000, max_iter=120, early_stopping=True, n_iter_no_change=8, random_state=0).fit(X[:ntr], aS[:ntr])
    ok = m.predict(X[ntr:]) == aS[ntr:]
    return ok, m.n_iter_


t0 = time.time()
out(f"quiet final states {B} (seed 101); train {ntr}, test {B - ntr}; majority class {np.bincount(aS[ntr:]).max() / (B - ntr):.3f}")
out("MLP 256-256 (early stopping on 10% of the training states): accuracy for a_S on the test states")
bef = (aS > aM)[ntr:]
for nm, (ok, it) in zip(F, Parallel(n_jobs=4)(delayed(fit)(X) for X in F.values())):
    out(f"   {nm:28s} {ok.mean():.3f}   (S before M {ok[bef].mean():.3f}, S after M {ok[~bef].mean():.3f}; by a_S = 2..9: " + " ".join(f"{ok[aS[ntr:] == a].mean():.2f}" for a in range(2, 10)) + f"; {it} epochs)")
out(f"({time.time() - t0:.0f} s)")
