"""Runner, 2026-12-30 (angle 'Other networks'). Step 6: how common are neurons that hold exactly the runner-up (threshold = S at every age) or exactly the
maximum (threshold = M), and do such networks do better?

For every neuron that reads the input (comparator or detector by function, as in o1): p_n(a) for a = 2..8 from a single 1.  'S-holder': |p| < 0.12 at all seven ages;
'M-holder': |p - 1| < 0.12 at all of them.  Checked on natural states (S > 0.2 M, 4..8 inputs read): rms of (threshold - S) / M or (threshold - M) / M.
Networks: accuracy >= 0.85 with a running answer (>= 0.85 of quiet states), so that weaker ones are included.  Control for the count: the same criterion around
other levels, |p - q| < 0.12 at all ages for q = 0.25, 0.5, 0.75.
Guess (after seeing 11 of the best): S-holder in 2/3 of the networks >= 0.95 and in fewer than 1/3 of those at 0.90 to 0.93; the control levels are rare.
Output: o6_holders.txt / .npz"""
import numpy as np

from nets import HERE, load

P = load(); O = dict(np.load(HERE / "o1_function.npz")); good = (O["named"] >= .85) | (O["keep"] == 0); keep, acc, F0 = O["keep"][good], O["acc"][good], O["F0"][good]; rng = np.random.default_rng(6)
X7 = rng.standard_normal((2500, 7)); Xs = {t: rng.standard_normal((1200, t)) for t in (4, 5, 6, 7, 8)}; lev = (0, .25, .5, .75, 1); cnt, err, spread = [], [], []


def state(w, WT, X):
    h = np.zeros((len(w), len(X), 16))
    for s in range(X.shape[1]):
        h = np.maximum(X[None, :, s, None] * w[:, None] + h @ WT, 0)
    return h


q = np.argsort(-X7, 1); R = np.arange(len(X7)); M7, S7 = X7[R, q[:, 0]], X7[R, q[:, 1]]; k7 = (S7 > .2 * M7) & (np.maximum(q[:, 0], q[:, 1]) <= 4)
for c in range(0, len(keep), 24):
    j = keep[c:c + 24]; w, WT = P["w"][j], P["W"][j].transpose(0, 2, 1); w1 = w[:, None]; h = state(w, WT, X7)[:, k7]; pre = h @ WT
    low, big = (pre > 0).mean(1) > .5, (1.3 * M7[k7][None, :, None] * w1 + pre > 0).mean(1) > .5; use = (low & ~big & ((h > 0).mean(1) > .5)) | (~low & big)
    one = np.maximum(w1, 0); p = []
    for a in range(1, 9):
        p.append((-(one @ WT) / w1)[:, 0]); one = np.maximum(one @ WT, 0)
    p = np.stack(p, 1)[:, 1:]                                             # ages 2..8
    cnt.append(np.stack([(use & (abs(p - l).max(1) < .12)).sum(1) for l in lev], 1)); spread.append(np.where(use, p.std(1), np.nan))
    E = [[], []]
    for t, X in Xs.items():
        q = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, q[:, 0]], X[R, q[:, 1]]; k = S > .2 * M; th = -(state(w, WT, X)[:, k] @ WT) / w1
        E[0].append((th - S[k][None, :, None]) / M[k][None, :, None]); E[1].append((th - M[k][None, :, None]) / M[k][None, :, None])
    e = [np.sqrt((np.concatenate(z, 1) ** 2).mean(1)) for z in E]; err.append(np.stack([np.where(use & (abs(p - l).max(1) < .12), z, np.nan) for l, z in ((0, e[0]), (1, e[1]))], 1))
cnt, err = np.concatenate(cnt), np.concatenate(err); hS, hM = cnt[:, 0] > 0, cnt[:, 4] > 0; np.savez(HERE / "o6_holders.npz", keep=keep, acc=acc, cnt=cnt, err=err, F0=F0)
out = [f"{len(keep) - 1} networks; share of networks with at least one neuron whose p stays within 0.12 of the level at ages 2..8", "band          n    level 0 (S)   0.25    0.5    0.75    1 (M)    both S and M    floor F0/S with | without an S-holder"]
for lo, hi in ((.85, .90), (.90, .93), (.93, .95), (.95, 1)):
    b = (acc >= lo) & (acc < hi) & (keep > 1); md = lambda m: f"{np.median(F0[b & m]):+.2f}" if (b & m).sum() > 2 else "  - "
    out.append(f"{lo:.2f}-{hi:.2f}  {b.sum():4d}      {hS[b].mean():.2f}       {(cnt[b, 1] > 0).mean():.2f}   {(cnt[b, 2] > 0).mean():.2f}   {(cnt[b, 3] > 0).mean():.2f}     {hM[b].mean():.2f}        {(hS & hM)[b].mean():.2f}               {md(hS)} | {md(~hS)}")
g = keep > 1; out += ["", "accuracy, median [10%, 90%]:"]
for nm, m in (("S- and M-holder", hS & hM), ("only an S-holder", hS & ~hM), ("only an M-holder", ~hS & hM), ("neither", ~hS & ~hM)):
    v = acc[g & m]; out.append(f"    {nm:18s} n {len(v):4d}   {np.median(v):.3f} [{np.quantile(v, .1):.3f}, {np.quantile(v, .9):.3f}]   share >= 0.95: {np.mean(v >= .95):.2f}")
out += ["", f"on natural states: rms (threshold - S) / M of the S-holders, median {np.nanmedian(np.nanmin(err[hS & g, 0], 1)):.3f}, 90% below {np.nanquantile(np.nanmin(err[hS & g, 0], 1), .9):.3f};  (threshold - M) / M of the M-holders {np.nanmedian(np.nanmin(err[hM & g, 1], 1)):.3f}, 90% below {np.nanquantile(np.nanmin(err[hM & g, 1], 1), .9):.3f}",
        f"ours: S-holders {cnt[keep == 0][0, 0]}, M-holders {cnt[keep == 0][0, 4]}"]
txt = "\n".join(out); print(txt); (HERE / "o6_holders.txt").write_text(txt + "\n", encoding="utf-8")
