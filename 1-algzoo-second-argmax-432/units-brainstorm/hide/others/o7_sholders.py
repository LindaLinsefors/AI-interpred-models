"""Runner, 2026-12-30 (angle 'Other networks'). Step 7: when is the threshold of an 'S-holder' (o6: p within 0.12 of 0 at ages 2..8 after a single 1) really S?
Best S-holder of each network that has one (accuracy >= 0.90); natural states, S > 0.2 M, 8 inputs read; rms and median of (threshold - S) / M by situation; and the
fit threshold = a M + b S + c T (T = third largest, positive part), M and S at least 2 steps old.
Guess: right (rms < 0.05) once both top inputs are at least 2 steps old, wrong in the step of a new maximum (the detector's pulse comes one step later).
Output: o7_sholders.txt"""
import numpy as np

from nets import HERE, load

P = load(); D = np.load(HERE / "o6_holders.npz"); ok = (D["cnt"][:, 0] > 0) & (D["acc"] >= .9) & (D["keep"] > 1); rng = np.random.default_rng(7); X = rng.standard_normal((20_000, 8))
q = np.argsort(-X, 1); R = np.arange(len(X)); M, S, T = X[R, q[:, 0]], X[R, q[:, 1]], np.maximum(X[R, q[:, 2]], 0); k = S > .2 * M; a, b = 8 - q[k, 0], 8 - q[k, 1]; X, M, S, T = X[k], M[k], S[k], T[k]
sit = {"all": a > 0, "newest = new maximum": a == 1, "maximum 2 steps old": a == 2, "newest = new runner-up": b == 1, "both >= 2 steps old": (a > 1) & (b > 1), "both >= 3 steps old": (a > 2) & (b > 2),
       ">= 3, S came first": (a > 2) & (b > a), ">= 3, M came first": (b > 2) & (a > b)}
rows, fits, w0 = [], [], []
for j, e in zip(D["keep"][ok], D["err"][ok]):
    n = int(np.nanargmin(e[0])); w, W = P["w"][j], P["W"][j]; h = np.zeros((len(X), 16))
    for s in range(8):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    y = -(h @ W[n]) / w[n]; d = (y - S) / M; rows.append([np.sqrt(np.mean(d[m] ** 2)) for m in sit.values()] + [np.median(d[m]) for m in sit.values()]); m = sit["both >= 2 steps old"]
    A = np.c_[M, S, T][m] / M[m, None]; co = np.linalg.lstsq(A, y[m] / M[m], rcond=None)[0]; fits.append(np.r_[co, np.sqrt(np.mean((y[m] / M[m] - A @ co) ** 2))]); w0.append(w[n] < 0)
rows, fits = np.array(rows), np.array(fits); f = lambda v: f"{np.median(v):+.3f} [{np.quantile(v, .1):+.3f}, {np.quantile(v, .9):+.3f}]"
out = [f"{ok.sum()} networks with an S-holder (accuracy >= 0.90), {np.mean(w0):.2f} of the holders are comparators; median [10%, 90%] over networks", "situation                    rms (threshold - S) / M         median (threshold - S) / M"]
for i, nm in enumerate(sit):
    out.append(f"{nm:26s}   {f(rows[:, i])}   {f(rows[:, i + len(sit)])}")
out.append("fit, both >= 2 steps old: M " + f(fits[:, 0]) + "  S " + f(fits[:, 1]) + "  T " + f(fits[:, 2]) + "  rms left " + f(fits[:, 3]))
txt = "\n".join(out); print(txt); (HERE / "o7_sholders.txt").write_text(txt + "\n", encoding="utf-8")
