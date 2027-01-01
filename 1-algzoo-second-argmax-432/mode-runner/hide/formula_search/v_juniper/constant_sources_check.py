"""Juniper, 2026-12-31.  Recomputation of Runner's constant_sources.py (2026-12-15) with separate code and other seeds.

Runner's claim: in the main case (maximum M_t and runner-up S_t both at least two steps old, S_t > 0) a fit of the
runner coordinate per pair of ages,  zeta ~ c_M M_t + c_S S_t + c_P S_prev+,  gets better with one constant per cell
(0.635% -> 0.583% of the variance left), and that constant comes from the NEGATIVE inputs after the event: every
input x adds  c x  to the runner coordinate directly (c = l . w = +0.101 in units of w_4), also when x < 0, and the
runner mode carries it on with 0.9735 per step.  Evidence: replacing the positive parts of the unseen inputs by 0
leaves the constant's gain unchanged; setting the inputs after the event to 0 entirely removes it.

I read only the docstring and the output of Runner's script, not its code.  Nothing here uses Runner's helpers:
weights from the .npz, the runner mode's left vector from numpy's eig, my own bookkeeping of the top two and S_prev.

Words.  State = (sequence, step t), t uniform on 2..9, one state per sequence.  Event = the step at which the newer
of M_t, S_t arrived.  S_prev = the runner-up just before the event (second largest of the inputs before it; counted
as 0 if negative or if fewer than two inputs came before).  G1 = the inputs after the event (all below S_t).
G2 = the inputs before the event other than the two largest of them (all below S_prev).  Cell = (age of M_t, age of S_t).
zeta = l . h_t[non-pulse neurons] / w_4, l = left eigenvector of the resting map for eigenvalue 0.9735, scaled so
that l . W[non-pulse, 4] = 1.  "Left" = residual sum of squares on the test set / total variance of the ORIGINAL zeta
there; gain = left without the constant minus left with it.

Arms (the network is run again on the changed inputs; M_t, S_t, S_prev and the ages do not change):
  positive parts zeroed: x -> min(x, 0) in G1, in G2, in both;
  set to 0:              x -> 0 in G1; in G2 only where S_prev > 0; both;
  G1 negative parts zeroed: x -> max(x, 0) in G1 (for the size of the negative parts' effect).
A second route, mine, with no counterfactual: add  L- = sum over G1 of min(x, 0) 0.9735^(age of x)  as a column per
cell (and L+ with max(x, 0)).  If the claim is right, the fitted coefficient of L- is c in every cell and the
constant has nothing left to do.

Guesses written before the first run (2026-12-31 01:51):
  G1  original: left 0.63-0.64% without and 0.58-0.59% with the constant, gain 0.05 points.
  G2  positive parts zeroed (G1, G2, both): gain within 0.01 points of the original.
  G3  G1 set to 0: gain below 0.005 points; both set to 0: below 0.005; G2 set to 0: gain still at least 0.04.
  G4  effect of G1's negative parts against c L-: slope 0.95 to 1.03, R2 at least 0.93.
  G5  coefficient of L- within 0.015 of c in cells holding 90% of the states; with L- in the fit the constant's
      gain is below 0.01 points.  Coefficient of L+ clearly larger than c, 0.15 to 0.35 (inputs above neuron 5's
      level are written, not only added).
Why I expect G2 and G3 (my own reasoning, to be judged by the numbers): for a later input x < S the mean positive
part, (pdf(0) - pdf(S)) / cdf(S), grows roughly in proportion to S and can be taken up by c_S S, while the mean
negative part, -pdf(0) / cdf(S), is close to a constant for S above 0.5, which no term of the fit can take up.

Added after the first run (2026-12-31 01:55; first output kept as constant_sources_check_first_run.txt).  G1 to G4
held.  G5 failed in its first half: the coefficient of L- is 0.089 to 0.093, not c = 0.101.  The counterfactual
slopes (part B) are 0.97 to 0.99, so I think the low coefficient is an artefact of the fit and not a smaller effect:
a positive later input acts with slope c below neuron 5's level and with much more above it, and one column L+ with
its kink at 0 cannot follow that.  Test (part D): split L+ at 0.74 S_t (neuron 5's level in the median) into
L+a = sum of clip(x, 0, 0.74 S_t) 0.9735^age  and  L+b = sum of max(x - 0.74 S_t, 0) 0.9735^age.
  G6  with L+a and L+b in place of L+, the weighted mean coefficient of L- is 0.095 to 0.107, the coefficient of L+a
      is 0.08 to 0.13 and that of L+b is above 0.5.  If the coefficient of L- stays near 0.09, my explanation is wrong.

Outcome (2026-12-31 01:57; seeds 1501 / 1502, 1.43M states each; Runner's were 31 / 32).
  Runner's table reproduces within 0.002 points in every cell.  Gain of the constant: 0.052 (original); 0.054, 0.051,
  0.053 (positive parts zeroed in G1, G2, both); 0.001 (G1 set to 0); 0.047 (G2 set to 0); 0.000 (both).
  G1 to G4 held (slopes 0.97 and 0.99, R2 0.94 and 0.96, for the two ways of taking the difference).
  G5: with L- in the fit the constant's gain is 0.004 (held).  The coefficient of L- is 0.089 to 0.093 with one
  column L+ (failed: within 0.015 of c in cells holding 50% of the states, not 90%).
  G6 held: with L+ split at 0.74 S_t the coefficient of L- is 0.096 to 0.099, that of L+a is 0.098 to 0.101 and
  that of L+b about 1.0 (0.07 to 2.0 by cell); 86% of the states are in cells within 0.015 of c.
  So every later input below neuron 5's level, negative or positive, adds c x = 0.10 x to the runner coordinate, and
  what lies above that level adds about ten times as much per unit.  The constant per cell stands in for the
  negative ones: their mean hardly depends on S_t, so no other term of the fit can take it up.

Output: constant_sources_check.txt.   Run: python -B constant_sources_check.py   (about 2 minutes)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
d = np.load(HERE.parents[4] / "reverse-engineered-networks" / "1-algzoo-second-argmax-432" / "code" / "m16_10_weights.npz")
w, W = d["W_ih"][:, 0].astype(float), d["W_hh"].astype(float)
NP = [n for n in range(16) if n not in (4, 5, 9)]                     # non-pulse neurons
lam, vl = np.linalg.eig(W[np.ix_(NP, NP)].T)
k = int(np.argmin(abs(lam - 0.9735)))
assert abs(lam[k].imag) < 1e-12 and abs(lam[k].real - 0.9735) < 1e-3
LAM = lam[k].real
ell = vl[:, k].real
ell = ell / (ell @ W[NP, 4])                                          # l . W[non-pulse, 4] = 1
C = ell @ w[NP] / w[4]                                                # direct term per unit of input, in units of w_4
J = np.arange(10)
CARRY = LAM ** (9 - J)                                                # 0.9735^(age of the input)
VERSIONS = ["original", "G1 positive parts zeroed", "G2 positive parts zeroed", "both positive parts zeroed",
            "G1 set to 0 (whole inputs)", "G2 set to 0 where S_prev > 0", "both set to 0", "G1 negative parts zeroed"]
COLS = ["M", "S", "P", "1", "L-", "L+", "L+a", "L+b"]


def zeta(Z):
    h = np.zeros((len(Z), 16))
    for j in range(10):
        h = np.maximum(h @ W.T + Z[:, j, None] * w, 0)
    return h[:, NP] @ ell / w[4]


def collect(seed, n_chunks=4, n=1_000_000):
    st, tot = {}, np.zeros((3, 6))                                    # tot: sums for the two effect regressions, and means
    for s in np.random.SeedSequence(seed).spawn(n_chunks):
        rng = np.random.default_rng(s)
        X, t = rng.standard_normal((n, 10)), rng.integers(2, 10, n)
        real = J[None, :] >= (9 - t)[:, None]                         # x_0..x_t sit at the end, zeros in front
        Zm = np.where(real, X, -np.inf)
        o = np.argsort(-Zm, axis=1)[:, :2]
        r = np.arange(n)
        keep = (o[:, 0] <= 7) & (o[:, 1] <= 7) & (Zm[r, o[:, 1]] > 0)  # both at least two steps old, S_t > 0
        X, real, Zm, o = X[keep], real[keep], Zm[keep], o[keep]
        r = np.arange(len(X))
        pM, pS = o[:, 0], o[:, 1]
        M, S = Zm[r, pM], Zm[r, pS]
        pe = np.maximum(pM, pS)                                       # position of the event
        before = real & (J[None, :] < pe[:, None])
        Zb = np.where(before, X, -np.inf)
        ob = np.argsort(-Zb, axis=1)[:, :2]
        assert (ob[:, 0] == np.minimum(pM, pS)).all()                 # the largest before the event is the older of the two
        Sprev = Zb[r, ob[:, 1]]                                       # -inf if only one input came before
        P = np.maximum(Sprev, 0)
        G1 = real & (J[None, :] > pe[:, None])
        G2 = before & (J[None, :] != ob[:, :1]) & (J[None, :] != ob[:, 1:])
        assert (np.where(G1, X, -np.inf).max(1) < S).all() and (np.where(G2, X, -np.inf).max(1) <= Sprev).all()
        Z = np.where(real, X, 0.0)
        neg, ok2 = np.minimum(Z, 0), (Sprev > 0)[:, None]
        ver = [Z, np.where(G1, neg, Z), np.where(G2, neg, Z), np.where(G1 | G2, neg, Z), np.where(G1, 0.0, Z),
               np.where(G2 & ok2, 0.0, Z), np.where(G1 | (G2 & ok2), 0.0, Z), np.where(G1, np.maximum(Z, 0), Z)]
        Y = np.column_stack([zeta(v) for v in ver])
        Lm = (np.where(G1, neg, 0.0) * CARRY).sum(1)
        Lp = (np.where(G1, np.maximum(Z, 0), 0.0) * CARRY).sum(1)
        F5 = 0.74 * S[:, None]                                        # neuron 5's level when the later inputs arrived (median)
        La = (np.where(G1, np.clip(Z, 0, F5), 0.0) * CARRY).sum(1)
        Lb = (np.where(G1, np.maximum(Z - F5, 0), 0.0) * CARRY).sum(1)
        D = np.column_stack([M, S, P, np.ones_like(M), Lm, Lp, La, Lb])
        cell = (9 - pM) * 10 + (9 - pS)
        for c in np.unique(cell):
            q = cell == c
            e = st.setdefault(int(c), {"n": 0, "A": 0.0, "b": 0.0, "yy": 0.0, "sy": 0.0})
            e["n"] += int(q.sum()); e["A"] = e["A"] + D[q].T @ D[q]; e["b"] = e["b"] + D[q].T @ Y[q]
            e["yy"] = e["yy"] + (Y[q] ** 2).sum(0); e["sy"] = e["sy"] + Y[q].sum(0)
        # effect of G1's negative parts, two ways, against the linear term c L-
        p = C * Lm
        for i, eff in ((0, Y[:, 0] - Y[:, 7]), (1, Y[:, 1] - Y[:, 4])):
            tot[i] += [len(p), eff.sum(), p.sum(), (eff * p).sum(), (eff ** 2).sum(), (p ** 2).sum()]
        tot[2] += [len(p), (Y[:, 0] - Y[:, 1]).sum(), (Y[:, 0] - Y[:, 2]).sum(), 0, 0, 0]
    return st, tot


fit, _ = collect(1501)
test, tot = collect(1502)
N = sum(s["n"] for s in test.values())
SY0 = sum(s["sy"][0] for s in test.values())
VAR0 = sum(s["yy"][0] for s in test.values()) - SY0 ** 2 / N         # N times the variance of the original zeta


def beta(c, idx, v):
    g = fit.get(c)
    if g is None or g["n"] < 20:
        return np.zeros(len(idx))
    return np.linalg.lstsq(g["A"][np.ix_(idx, idx)], g["b"][idx, v], rcond=None)[0]


def left(idx, v):
    rss = 0.0
    for c, s in test.items():
        b = beta(c, idx, v)
        rss += s["yy"][v] - 2 * b @ s["b"][idx, v] + b @ s["A"][np.ix_(idx, idx)] @ b
    return rss / VAR0


def coef(idx, v, col, cells):
    """Fitted coefficient of column col per cell (cells with at least 2000 fit states), and the cells' sizes."""
    cs = [c for c in cells if fit[c]["n"] >= 2000]
    return np.array([beta(c, idx, v)[idx.index(col)] for c in cs]), np.array([fit[c]["n"] for c in cs])


def wq(x, wt, q):
    o = np.argsort(x)
    return np.interp(q, np.cumsum(wt[o]) / wt.sum(), x[o])


out = [f"main case, S_t > 0: {sum(s['n'] for s in fit.values()):,} fit (seed 1501) / {N:,} test (seed 1502) states.  "
       f"Variance of the original zeta / w_4 = {VAR0 / N:.3f}, mean {SY0 / N:.3f}",
       f"runner mode: eigenvalue {LAM:.4f};  c = l . w / w_4 = {C:+.4f}", "",
       "A. Variance left, relative to the variance of the original zeta (test set); constant = one per cell",
       f"{'version':34s}{'free per cell':>14s}{'+ constant':>12s}{'gain':>9s}   constant in the cells with the newer input 2 steps old: mean (min to max)"]
a2 = [c for c in fit if min(c // 10, c % 10) == 2]
for v, name in enumerate(VERSIONS[:7]):
    l0, l1 = left([0, 1, 2], v), left([0, 1, 2, 3], v)
    cc, _ = coef([0, 1, 2, 3], v, 3, a2)
    out.append(f"{name:34s}{l0:14.3%}{l1:12.3%}{l0 - l1:9.3%}   {cc.mean():+.3f} ({cc.min():+.2f} to {cc.max():+.2f})")
n4, e1, e2 = tot[2, :3]
out += ["", f"mean effect on zeta of the positive parts of G1: {e1 / n4:+.3f}, of G2: {e2 / n4:+.3f}", "",
        "B. Effect of G1's negative parts on zeta, against the linear term c L-  (L- = sum over G1 of min(x, 0) 0.9735^age)"]
for i, name in ((0, "original minus (G1 negative parts zeroed)"), (1, "(G1 positive parts zeroed) minus (G1 set to 0)")):
    n, se, sp, sep, see, spp = tot[i]
    cov, ve, vp = sep / n - se * sp / n ** 2, see / n - (se / n) ** 2, spp / n - (sp / n) ** 2
    out.append(f"  {name:48s} mean {se / n:+.3f}; linear term mean {sp / n:+.3f}; slope {cov / vp:.3f}, "
               f"slope through 0 {sep / spp:.3f}, R2 {cov ** 2 / ve / vp:.3f}")
out += ["", "C. Second route, original inputs only: L- and L+ as columns per cell (one coefficient per cell each)",
        f"{'columns per cell':34s}{'left':>10s}{'+ constant':>12s}{'gain':>9s}"]
for name, idx in (("M, S, P", [0, 1, 2]), ("M, S, P, L-", [0, 1, 2, 4]), ("M, S, P, L+", [0, 1, 2, 5]), ("M, S, P, L-, L+", [0, 1, 2, 4, 5])):
    l0, l1 = left(idx, 0), left(sorted(idx + [3]), 0)
    out.append(f"{name:34s}{l0:10.3%}{l1:12.3%}{l0 - l1:9.3%}")
allc = list(fit)
for col, name in ((4, "L-"), (5, "L+")):
    for idx in ([0, 1, 2, 4, 5], [0, 1, 2, 3, 4, 5]):
        cc, nn = coef(idx, 0, col, allc)
        out.append(f"  coefficient of {name} per cell, columns {' '.join(COLS[i] for i in idx):20s}: weighted mean {np.average(cc, weights=nn):+.3f}, "
                   f"5% {wq(cc, nn, 0.05):+.3f}, median {wq(cc, nn, 0.5):+.3f}, 95% {wq(cc, nn, 0.95):+.3f}   ({len(cc)} cells, c = {C:+.3f})")
cc, nn = coef([0, 1, 2, 3, 4, 5], 0, 4, allc)
out.append(f"  share of the states in cells where the coefficient of L- is within 0.015 of c: {nn[abs(cc - C) < 0.015].sum() / nn.sum():.1%}")
out += ["", "D. As C, with L+ split at 0.74 S_t:  L+a = sum of clip(x, 0, 0.74 S_t) 0.9735^age,  L+b = sum of max(x - 0.74 S_t, 0) 0.9735^age",
        f"{'columns per cell':34s}{'left':>10s}{'+ constant':>12s}{'gain':>9s}"]
idx = [0, 1, 2, 4, 6, 7]
l0, l1 = left(idx, 0), left(sorted(idx + [3]), 0)
out.append(f"{'M, S, P, L-, L+a, L+b':34s}{l0:10.3%}{l1:12.3%}{l0 - l1:9.3%}")
for col in (4, 6, 7):
    for ix in (idx, sorted(idx + [3])):
        cc, nn = coef(ix, 0, col, allc)
        out.append(f"  coefficient of {COLS[col]:3s} per cell, columns {' '.join(COLS[i] for i in ix):22s}: weighted mean {np.average(cc, weights=nn):+.3f}, "
                   f"5% {wq(cc, nn, 0.05):+.3f}, median {wq(cc, nn, 0.5):+.3f}, 95% {wq(cc, nn, 0.95):+.3f}")
cc, nn = coef(idx, 0, 4, allc)
out.append(f"  share of the states in cells where the coefficient of L- is within 0.015 of c: {nn[abs(cc - C) < 0.015].sum() / nn.sum():.1%}")
txt = "\n".join(out)
print(txt)
(HERE / "constant_sources_check.txt").write_text(txt + "\n", encoding="utf-8")
