"""Runner, 2026-12-30 (angle 'Other networks'). Step 2: how the maximum is hidden, and the threshold law, in networks that give a running answer.

Networks: accuracy >= 0.90 and the runner-up named in >= 0.85 of quiet states after 7 inputs (o1_function.npz, 'named'), + ours.
Comparators / detectors by function, as in o1_function.py.
hide   zero the comparators in a quiet state (after 7 inputs) and compare only the two top inputs: share with score(maximum) > score(runner-up); control:
       as many other neurons that are on.  (o1's version compared all entries, and the newest one won.)
law    threshold of comparator / detector n for the next input: theta = -W[n].h / w[n];  law theta = S + p_n(a) (M - S), p_n(a) = theta after a single 1 that is a
       steps old; nothing fitted.  Quiet and unquiet states after 4..8 inputs, S > 0.2 M.  rms error in units of M, mean over the neurons; share of the variance of
       theta / M left; for comparison the best law without S, theta = c_n(a) M with c fitted per age (share of variance left).
tie    theta / S after two equal inputs (1, 1) at all positions, then zeros: mean and sd over positions (law: 1, 0).
Guesses: hide > 0.9 in most networks, control < 0.3.  law: rms 0.06 for ours, 0.1 for the others, falling with accuracy; it beats the law without S in most.
Output: o2_thresholds.npz / .txt"""
import numpy as np

from nets import HERE, load

P = load(); O = dict(np.load(HERE / "o1_function.npz")); good = ((O["acc"] >= .9) & (O["named"] >= .85)) | (O["keep"] == 0); keep, acc = O["keep"][good], O["acc"][good]; rng = np.random.default_rng(2)
Xs = {t: rng.standard_normal((2500, t)) for t in (4, 5, 6, 7, 8)}; X7 = rng.standard_normal((5000, 7))
res = {n: [] for n in ("hide", "ctrl", "rms", "left", "leftM", "tie", "tiesd", "nc", "np")}; prof = []
for c in range(0, len(keep), 24):
    j = keep[c:c + 24]; w, W, WT, UT = P["w"][j], P["W"][j], P["W"][j].transpose(0, 2, 1), P["U"][j].transpose(0, 2, 1); n = len(j); w1 = w[:, None]
    step = lambda h, x: np.maximum(np.asarray(x)[..., None] * w1 + h @ WT, 0)

    def state(X):
        h = np.zeros((n, len(X), 16))
        for s in range(X.shape[1]):
            h = step(h, np.broadcast_to(X[:, s], (n, len(X))))
        return h
    q = np.argsort(-X7, 1); R = np.arange(len(X7)); M, S = X7[R, q[:, 0]], X7[R, q[:, 1]]; k = (S > .2 * M) & (np.maximum(q[:, 0], q[:, 1]) <= 4)
    h = state(X7)[:, k]; iM, iS, M = q[k, 0], q[k, 1], M[k]; R = np.arange(k.sum())
    low, big = step(h, np.zeros((n, len(R)))) > 0, step(h, np.broadcast_to(1.3 * M, (n, len(R)))) > 0
    comp = ((h > 0).mean(1) > .5) & (low.mean(1) > .5) & (big.mean(1) < .5); det = (low.mean(1) < .5) & (big.mean(1) > .5)
    gap = lambda m: ((lambda s: s[:, R, 6 - iM + 0] * 0 + s[:, R, 9 - (6 - iM)] - s[:, R, 9 - (6 - iS)])((h * m) @ UT) > 0).mean(1)
    res["hide"].append(gap(~comp[:, None])); ct = np.zeros(n)
    for _ in range(10):
        m = np.ones((n, 1, 16), bool)
        for i in range(n):
            cand = np.flatnonzero(((h[i] > 0).mean(0) > .5) & ~comp[i]); m[i, 0, rng.permutation(cand)[:comp[i].sum()]] = False
        ct += gap(m) / 10
    res["ctrl"].append(ct); res["nc"].append(comp.sum(1)); res["np"].append(det.sum(1))
    use = comp | det; th = lambda h: -(h @ WT) / w1
    one = np.maximum(w1, 0); p = []
    for a in range(1, 9):
        p.append(th(one)[:, 0]); one = np.maximum(one @ WT, 0)
    p = np.stack(p, 1)                                                   # (n, age - 1, 16)
    Y, L, G, A = [], [], [], []
    for t, X in Xs.items():
        q = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = S > .2 * M; a = (t - q[:, 0])[k]; M, S = M[k], S[k]
        y = th(state(X)[:, k]) / M[:, None]; Y.append(y); L.append((S / M)[None, :, None] + p[:, a - 1] * (1 - S / M)[None, :, None]); A.append(a)
    Y, L, A = np.concatenate(Y, 1), np.concatenate(L, 1), np.concatenate(A); fitM = np.zeros_like(Y)
    for a in np.unique(A):
        fitM[:, A == a] = Y[:, A == a].mean(1, keepdims=True)
    e, v, eM = ((Y - L) ** 2).mean(1), Y.var(1), ((Y - fitM) ** 2).mean(1); mean = lambda z: np.array([np.median(z[i][use[i]]) if use[i].any() else np.nan for i in range(n)])
    res["rms"].append(mean(np.sqrt(e))); res["left"].append(mean(e / v)); res["leftM"].append(mean(eM / v))
    pr = [(i1, i2) for i1 in range(8) for i2 in range(i1 + 1, 8)]; B = np.zeros((len(pr), 8)); B[np.arange(len(pr)), [a for a, _ in pr]] = B[np.arange(len(pr)), [b for _, b in pr]] = 1
    T = th(state(B)); res["tie"].append(mean(T.mean(1))); res["tiesd"].append(mean(T.std(1))); prof.append(p)
res = {k: np.concatenate(v) for k, v in res.items()}; np.savez(HERE / "o2_thresholds.npz", keep=keep, acc=acc, prof=np.concatenate(prof), **res)
f = lambda v: f"{np.nanmedian(v):6.2f} [{np.nanquantile(v, .1):5.2f}, {np.nanquantile(v, .9):5.2f}]"
cols = ("hide", "ctrl", "rms", "left", "leftM", "tie", "tiesd"); out = [f"{len(keep) - 1} networks with a running answer; median [10%, 90%] over networks", "band          n   " + " ".join(f"{c:^21s}" for c in cols)]
for nm, b in [("ours", keep == 0)] + [(f"{lo:.2f}-{hi:.2f}", (acc >= lo) & (acc < hi) & (keep > 1)) for lo, hi in ((.90, .93), (.93, .95), (.95, 1))]:
    out.append(f"{nm:10s} {b.sum():4d}   " + " ".join(f(res[c][b]) for c in cols))
g = keep > 1; rk = lambda v: np.argsort(np.argsort(v)); out.append("rank correlation with accuracy: " + "  ".join(f"{c} {np.corrcoef(rk(res[c][g]), rk(acc[g]))[0, 1]:+.2f}" for c in cols))
out.append(f"law beats 'no S' in {np.mean(res['left'][g] < res['leftM'][g]):.2f} of the networks; >= 0.95: {np.mean((res['left'] < res['leftM'])[acc >= .95]):.2f}")
txt = "\n".join(out); print(txt); (HERE / "o2_thresholds.txt").write_text(txt + "\n", encoding="utf-8")
