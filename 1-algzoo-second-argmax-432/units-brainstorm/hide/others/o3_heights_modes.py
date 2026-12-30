"""Runner, 2026-12-30 (angle 'Other networks'). Step 3: additivity over heights, and the modes, in the same networks (accuracy >= 0.90, running answer) + ours.

heights  state after 10 nonnegative inputs (negatives set to 0) against the sum over height slices of the responses to the 0-1 sequences:
         eh = rms length of the difference / rms length of the state; answers: share where the summed scores name the same input as the network.
control  the same sequence cut in two parts by giving each input a random share u, 1 - u (er), as in runner_control2.py; also eh for untrained networks
         (PyTorch's default init, same shapes).
modes    resting map = W on the neurons that are on in more than half of the quiet low-input steps: number of real eigenvalues in [0.9, 1.1]; angle and size of the
         longest-lived complex pair; |A w| / |w| in units where each neuron is divided by its rms activity (is the newest input forgotten after one step?).
Guesses: eh 0.09 for ours, 0.1 to 0.2 for the others, er 0.35 to 0.7; eh falls with accuracy. Two real eigenvalues near 1 in more than half; angle 36 to 50 deg in 70%.
Output: o3_heights_modes.npz / .txt"""
import numpy as np

from nets import HERE, load

P = load(); O = dict(np.load(HERE / "o1_function.npz")); good = ((O["acc"] >= .9) & (O["named"] >= .85)) | (O["keep"] == 0); keep, acc = O["keep"][good], O["acc"][good]; rng = np.random.default_rng(3)
N = 400; X = np.maximum(rng.standard_normal((N, 10)), 0); srt = np.sort(X, 1); H = np.concatenate([srt[:, :1], np.diff(srt, axis=1)], 1)          # slice widths
B = (X[:, None, :] >= srt[:, :, None]).astype(float) * (srt[:, :, None] > 0); u = rng.random((N, 10)); X7 = rng.standard_normal((3000, 7))


def final(w, WT, X):
    h = np.zeros((len(w), len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[None, :, t, None] * w[:, None] + h @ WT, 0)
    return h


def cuts(w, W, U):
    WT, UT = W.transpose(0, 2, 1), U.transpose(0, 2, 1); h = final(w, WT, X); hs = (final(w, WT, B.reshape(-1, 10)).reshape(len(w), N, 10, 16) * H[None, :, :, None]).sum(2)
    hr = final(w, WT, X * u) + final(w, WT, X * (1 - u)); L = lambda d: np.sqrt((d ** 2).sum((1, 2)) / (h ** 2).sum((1, 2)))
    a = (h @ UT).argmax(2); return L(hs - h), L(hr - h), ((hs @ UT).argmax(2) == a).mean(1), ((hr @ UT).argmax(2) == a).mean(1)


res = {n: [] for n in ("eh", "er", "sh", "sr", "real1", "angle", "size", "echo", "non")}
q = np.argsort(-X7, 1); R = np.arange(len(X7)); M, S = X7[R, q[:, 0]], X7[R, q[:, 1]]; quiet = (S > .2 * M) & (np.maximum(q[:, 0], q[:, 1]) <= 4)
for c in range(0, len(keep), 24):
    j = keep[c:c + 24]; w, W, U = P["w"][j], P["W"][j], P["U"][j]
    for n, v in zip(("eh", "er", "sh", "sr"), cuts(w, W, U)):
        res[n].append(v)
    h = final(w, W.transpose(0, 2, 1), X7[quiet])
    for i in range(len(j)):
        low = np.maximum(h[i] @ W[i].T, 0); on = np.flatnonzero((low > 0).mean(0) > .5); sc = np.sqrt((h[i][:, on] ** 2).mean(0)) + 1e-9; A = W[i][np.ix_(on, on)]; lam = np.linalg.eigvals(A)
        re = lam[abs(lam.imag) < 1e-9].real; co = lam[lam.imag > 1e-9]; top = co[np.argmax(abs(co))] if len(co) else np.nan
        res["real1"].append(((re > .9) & (re < 1.1)).sum()); res["angle"].append(np.degrees(np.angle(top))); res["size"].append(abs(top)); res["non"].append(len(on))
        res["echo"].append(np.linalg.norm(A @ w[i][on] / sc) / np.linalg.norm(w[i][on] / sc))
res = {k: np.concatenate(v) if np.ndim(v[0]) else np.array(v, float) for k, v in res.items()}
np.savez(HERE / "o3_heights_modes.npz", keep=keep, acc=acc, **res)
b = 1 / np.sqrt(16); ini = lambda *s: rng.uniform(-b, b, s); K = 48; e0 = cuts(ini(K, 16), ini(K, 16, 16), ini(K, 10, 16))
f = lambda v: f"{np.nanmedian(v):6.2f} [{np.nanquantile(v, .1):5.2f}, {np.nanquantile(v, .9):5.2f}]"
cols = ("eh", "er", "sh", "sr", "real1", "angle", "size", "echo", "non"); out = [f"{len(keep) - 1} networks; median [10%, 90%]", "band          n   " + " ".join(f"{c:^21s}" for c in cols)]
for nm, bb in [("ours", keep == 0)] + [(f"{lo:.2f}-{hi:.2f}", (acc >= lo) & (acc < hi) & (keep > 1)) for lo, hi in ((.90, .93), (.93, .95), (.95, 1))]:
    out.append(f"{nm:10s} {bb.sum():4d}   " + " ".join(f(res[c][bb]) for c in cols))
out.append(f"untrained  {K:4d}   " + " ".join(f(v) for v in e0))
g = keep > 1; rk = lambda v: np.argsort(np.argsort(np.nan_to_num(v))); out.append("rank correlation with accuracy: " + "  ".join(f"{c} {np.corrcoef(rk(res[c][g]), rk(acc[g]))[0, 1]:+.2f}" for c in cols))
h = np.histogram(res["angle"][g], [0, 20, 30, 36, 40, 45, 50, 60, 90, 181])[0]; out.append("angle of the longest-lived rotation, networks per bin (0 20 30 36 40 45 50 60 90 180): " + " ".join(map(str, h)))
out.append("number of real eigenvalues in [0.9, 1.1]: " + " ".join(f"{k}: {int((res['real1'][g] == k).sum())}" for k in range(5)))
txt = "\n".join(out); print(txt); (HERE / "o3_heights_modes.txt").write_text(txt + "\n", encoding="utf-8")
