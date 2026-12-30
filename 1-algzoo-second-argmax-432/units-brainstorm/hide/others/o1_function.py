"""Runner, 2026-12-30 (angle 'Other networks'). Step 1: the units defined by function only, in every network with accuracy >= 0.85 (+ ours, + ARC's zoo model).

State after 7 inputs, S > 0.2 M, maximum and runner-up at least 2 steps old ('quiet').  Old input of age a <-> row 9 - a of U.
K  = worth of one unit of the next input: slope of (score of the newest - mean score of the old ones) for a low next input (x from -M/2 to 0).
r  = remembered value = (score of the old input - score of the newest at x = 0) / K, as in units.md.
Measured per network (medians over states, units of M):
  rS   r(runner-up) - S;  rSw  its 80% width;   rM  r(maximum) - S;   rel  after a new input 1.3 M: r(old maximum) - M;   relw its 80% width
  FORCED BY THE TASK (any network that answers right at every step needs rS = 0, rM < 0, rel = 0).
  floor: an input v arrives, two zeros follow; its r against v / S for v = -1, 0, .25, .5, .75, .9, 1 times S.   F0 = r at v = 0 (in units of S), and the slope
  between v = 0.9 S and 1.0 S.    NOT FORCED: any r below S would do for a low input.
  hide: neurons that are on in the quiet state but switched off by a next input of 1.3 M ('comparators' by function); set them to 0 in the final state: share of
  states in which the maximum is then named; control: the same number of other neurons that are on, at random (mean over 10 draws).    NOT FORCED.
  nc, np: how many neurons that is; how many neurons are off in quiet steps and on after 1.3 M (new-maximum detectors).
Guesses: forced ones hold everywhere (|rS| < 0.05, |rel| < 0.1).  F0 between 0.5 and 0.9 in most good networks.  'hide' > 0.8 in more than half of the
networks >= 0.90, control < 0.3.  nc 3 to 6, np 1 to 2.
Output: o1_function.npz, o1_function.txt"""
import sys

import numpy as np

from nets import HERE, load

P = load(); keep = np.flatnonzero((P["acc"] >= .85) | (np.arange(len(P["acc"])) < 2)); rng = np.random.default_rng(1)
N, t = 6000, 7
X = rng.standard_normal((N, t)); q = np.argsort(-X, 1); R = np.arange(N); iM, iS = q[:, 0], q[:, 1]; M, S = X[R, iM], X[R, iS]
k = (S > .2 * M) & (np.maximum(iM, iS) <= t - 3); X, iM, iS, M, S = X[k], iM[k], iS[k], M[k], S[k]; N = len(M); R = np.arange(N)
q3 = lambda v: np.quantile(v, [.1, .5, .9], axis=1)
res = {n: [] for n in ("K", "Kw", "rS", "rSw", "rM", "rMw", "rel", "relw", "F0", "slope", "hide", "ctrl", "nc", "np", "named")}; curve = []
vs = np.array([-1, 0, .25, .5, .75, .9, 1.0])
for c in range(0, len(keep), 24):
    j = keep[c:c + 24]; w, WT, UT = P["w"][j][:, None], P["W"][j].transpose(0, 2, 1), P["U"][j].transpose(0, 2, 1); n = len(j)
    step = lambda h, x: np.maximum(np.asarray(x)[..., None] * w + h @ WT, 0)
    h = np.zeros((n, N, 16))
    for s in range(t):
        h = step(h, np.broadcast_to(X[:, s], (n, N)))
    old = [9 - (t - p) for p in range(t)]                                # row of input p once one more input has come
    diff = lambda s: s[:, :, 9] - s[:, :, old].mean(2)
    s0, s1 = step(h, np.zeros((n, N))) @ UT, step(h, np.broadcast_to(-M / 2, (n, N))) @ UT
    kk = (diff(s0) - diff(s1)) / (M / 2); K = np.median(kk, 1); res["K"].append(K); res["Kw"].append((np.quantile(kk, .9, axis=1) - np.quantile(kk, .1, axis=1)) / K)
    rem = lambda s, p, back: (s[:, R, 9 - back] - s[:, :, 9]) / K[:, None]
    a = q3((rem(s0, iS, t - iS) - S) / M); b = q3((rem(s0, iM, t - iM) - S) / M)
    big = step(h, np.broadcast_to(1.3 * M, (n, N))); s2 = step(big, np.zeros((n, N))) @ UT; d = q3((rem(s2, iM, t + 1 - iM) - M) / M)
    for nm, z in (("rS", a), ("rM", b), ("rel", d)):
        res[nm].append(z[1]); res[nm + "w"].append(z[2] - z[0])
    cv = []
    for v in vs:                                                         # an input v S arrives, then two zeros; its remembered value
        g = step(h, np.broadcast_to(v * S, (n, N))); g = step(g, np.zeros((n, N))); s3 = step(g, np.zeros((n, N))) @ UT; cv.append(np.median((s3[:, :, 7] - s3[:, :, 9]) / K[:, None] / S, 1))
    cv = np.array(cv).T; curve.append(cv); res["F0"].append(cv[:, 1]); res["slope"].append((cv[:, 6] - cv[:, 5]) / .1)
    on, off = h > 0, big <= 0; low = step(h, np.zeros((n, N))) > 0       # role by function: on in more than half of the quiet states, off after 1.3 M in more than half
    comp = (on.mean(1) > .5) & (low.mean(1) > .5) & (off.mean(1) > .5); det = (low.mean(1) < .5) & ((big > 0).mean(1) > .5)
    res["nc"].append(comp.sum(1)); res["np"].append(det.sum(1))
    fin = h @ UT; res["named"].append((fin[:, :, [9 - (t - 1 - p) for p in range(t)]].argmax(2) == iS).mean(1)); rows = [9 - (t - 1 - p) for p in range(t)]
    res["hide"].append((((h * ~comp[:, None]) @ UT)[:, :, rows].argmax(2) == iM).mean(1))
    ct = np.zeros(n)
    for _ in range(10):
        m = np.ones((n, 16), bool)
        for i in range(n):
            cand = np.flatnonzero((on[i].mean(0) > .5) & ~comp[i]); m[i, rng.permutation(cand)[:comp[i].sum()]] = False
        ct += (((h * m[:, None]) @ UT)[:, :, rows].argmax(2) == iM).mean(1) / 10
    res["ctrl"].append(ct)
res = {n: np.concatenate(v) for n, v in res.items()}; curve = np.concatenate(curve); acc = P["acc"][keep]
np.savez(HERE / "o1_function.npz", keep=keep, acc=acc, curve=curve, vs=vs, **res)
out = [f"{N:,} quiet states; {len(keep)} networks.  Per band of accuracy: median over networks [10%, 90%]"]
bands = [("ours", keep == 0), ("ARC zoo model", keep == 1)] + [(f"{lo:.2f}-{hi:.2f}", (acc >= lo) & (acc < hi) & (keep > 1)) for lo, hi in ((.85, .90), (.90, .93), (.93, .95), (.95, 1))]
out.append("network(s)       n  | " + " | ".join(f"{n:^20s}" for n in ("rS", "rSw", "rM", "rel", "relw")) + "\n" + " " * 21 + " | ".join(f"{n:^20s}" for n in ("F0 (units of S)", "slope", "hide", "ctrl", "nc / np")))
f = lambda v: f"{np.median(v):+.2f} [{np.quantile(v, .1):+.2f}, {np.quantile(v, .9):+.2f}]"
for nm, b in bands:
    out.append(f"{nm:14s} {b.sum():4d} | " + " | ".join(f(res[n][b]) for n in ("rS", "rSw", "rM", "rel", "relw")))
    out.append(" " * 21 + " | ".join(f(res[n][b]) for n in ("F0", "slope", "hide", "ctrl")) + f" | {np.median(res['nc'][b]):.0f} [{np.quantile(res['nc'][b], .1):.0f}, {np.quantile(res['nc'][b], .9):.0f}] / {np.median(res['np'][b]):.0f} [{np.quantile(res['np'][b], .1):.0f}, {np.quantile(res['np'][b], .9):.0f}]")
out.append("entry curve: remembered value / S of an input v two steps after it arrived, v / S = " + " ".join(f"{v:g}" for v in vs))
for nm, b in bands:
    out.append(f"    {nm:14s} " + " ".join(f"{x:+.2f}" for x in np.median(curve[b], 0)))
g = (keep > 1) & (acc >= .9)
out.append("rank correlation with accuracy among the networks >= 0.90: " + "  ".join(f"{n} {np.corrcoef(np.argsort(np.argsort(abs(res[n][g]))), np.argsort(np.argsort(acc[g])))[0, 1]:+.2f}" for n in ("rS", "rSw", "rM", "rel", "relw", "F0", "hide", "nc", "np", "Kw")))
txt = "\n".join(out); print(txt); (HERE / "o1_function.txt").write_text(txt + "\n", encoding="utf-8")
