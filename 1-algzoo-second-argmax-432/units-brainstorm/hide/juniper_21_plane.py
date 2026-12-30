"""Juniper, 2026-12-30 (units brainstorm, after Kestrel's view.md).  Attack on Runner's proposal:
'the level-runner plane is right and its eigen-directions are wrong; in that plane there are two fixed readings, the top
(thresholds of neurons 4, 6, 7, 8) and the floor (neuron 5, the newest place's score); the clock is the hidden lead'.

A (weights only).  Every reader's coefficients on the level and the runner coordinate, written as
   alpha x (neuron 4's threshold reading) + beta x (neuron 5's floor reading).  Two fixed readings means every reader is
   (alpha, 0) or (0, beta).  Also in that basis: the slow coordinate of the block comparators + neuron 2 alone (0.959), the
   belt's slow total read from the belt alone (1.025), and the uniform total over the belt's eight places.
B (states, N(0,1), next input x_t with t = 4..8, S > 0.2 M).  top = neuron 4's level, F = neuron 5's level (bisection).
   B1  does the maximum's remembered value follow S or F?
   B2  thresholds by age of the maximum: S + p(a)(M - S) against F + K(a)(top - F), and free fits in M, S, F
   B3  how F and top move in one step, by where x_t falls (Kestrel's rule: stays / 0.6 of the way / old top - 0.16 x)
   B4  the clock's radius: M and S, or top and F?
C (functional).  Accuracy when the comparators, neuron 4 (and neuron 2) no longer receive: the seven tape numbers; the eight
   belt neurons; the belt except its slow total.

Guesses written before running.
 G1  A: thresholds of 4, 6, 7, 8 are within |beta/alpha| < 0.15 of one direction and the newest place's score within
     |alpha/beta| < 0.15 of neuron 5's.  The core block's slow coordinate lies along 'top' (|beta/alpha| < 0.2) and the
     belt's slow total along 'floor' (|alpha/beta| < 0.2).
 G2  B1: the maximum's remembered value follows S: variance left by S + c M at most half of that by F + c M.
 G3  B2: both threshold laws leave about the same (within a factor 2) for comparators 6 and 7; adding F to M and S per
     age cuts the variance left by a third or more for comparators 1 and 8 (they read the belt's total).
 G4  B3: 'stays' holds (|median| < 0.01 M, sd < 0.06 M); the rate towards a candidate is 0.5-0.7 for a new runner-up but
     only 0.2-0.5 for an input between floor and runner-up; at a new maximum F' = old top - 0.16 x within sd 0.08 M.
 G5  C: cutting the tape's weights into 1, 6, 7, 8, 4 leaves accuracy 0.70-0.85 (so the cut by modes leaks like the cut by
     neurons); the belt reduced to its slow total gives 0.70-0.80.  Above 0.90 would mean the core needs one number
     from the belt.
Output: juniper_21_plane.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, levels, sample, step, w
import modes as md

ORD = md.ORD
A = W[np.ix_(ORD, ORD)]
CORE, BELT = [1, 6, 7, 8, 2], [0, 3, 10, 11, 12, 13, 14, 15]
iC, iB = [ORD.index(k) for k in CORE], [ORD.index(k) for k in BELT]
out = []
P = out.append
q = lambda v: "%+.3f [%+.3f, %+.3f]" % tuple(np.nanquantile(v, [0.5, 0.1, 0.9]))

# ---------------------------------------------------------------- A: reading directions in the slow plane
rL, rR = md.RIGHT["level"].real, md.RIGHT["runner"].real
row = lambda k: W[k, ORD]
readers = {}
for k in (4, 7, 6, 8, 1):
    readers[f"threshold of neuron {k}"] = -row(k) / w[k]
readers["floor: neuron 5 one step later"] = -(row(5) @ A) / (row(5) @ w[ORD])
readers["neuron 9 one step later"] = -(row(9) @ A) / (row(9) @ w[ORD])
d9 = U[9, ORD] - U[:9, ORD].mean(0)
readers["newest place's score against the mean old place"] = -(d9 @ A) / (d9 @ w[ORD])
readers["what neuron 2 receives"] = row(2) / 17.6
for k in (0, 3, 15):
    readers[f"what neuron {k} receives"] = row(k)
for a in (1, 2, 3, 5, 7):
    readers[f"score of the place {a} steps old, against the mean old place"] = (U[9 - a, ORD] - U[:9, ORD].mean(0)) / 61.8

lam_c, V_c = np.linalg.eig(W[np.ix_(CORE, CORE)])
L_c = np.linalg.inv(V_c)
kc = np.argmin(np.abs(lam_c - 0.959))
lam_s, V_s = np.linalg.eig(W[np.ix_(BELT, BELT)])
L_s = np.linalg.inv(V_s)
ks = np.argmin(np.abs(lam_s - 1.025))
pad = lambda v, idx: np.bincount(idx, weights=np.real(v), minlength=13)
core_slow = pad(L_c[kc], iC)
belt_slow = pad(L_s[ks], iB)
G = U[[9 - a for a in range(2, 10)]][:, BELT]                 # votes by age (2..9) from the belt neurons
belt_uniform = pad(G.sum(0), iB)
readers["BLOCK: slow coordinate of comparators + neuron 2 (0.959), read from them alone"] = core_slow
readers["BLOCK: the belt's slow total (1.025), read from the belt alone"] = belt_slow
readers["the belt's eight places added up with equal weights"] = belt_uniform
readers["EIGEN: level coordinate"] = md.LEFT["level"].real
readers["EIGEN: runner coordinate"] = md.LEFT["runner"].real

pair = lambda v: np.array([v @ rL, v @ rR])
basis = np.column_stack([pair(readers["threshold of neuron 4"]), pair(readers["floor: neuron 5 one step later"])])
P(f"A. Reading directions in the level-runner plane (weights only).  Block eigenvalues: comparators + neuron 2: {np.real(lam_c[kc]):.4f}; belt: {np.real(lam_s[ks]):.4f}")
P("   Each reader's coefficients on (level, runner) written as alpha x [neuron 4's threshold] + beta x [neuron 5's floor].")
P("   'angle' = atan2(beta, alpha) after scaling each to its largest: 0 deg = pure top, 90 deg = pure floor.  Last column: the same pair")
P("   as (level : runner) with unit-length patterns, the form Kestrel quotes (1 : 0.6 and 1 : -5.6).")
P(f"   {'reader':82s}  alpha     beta    angle | level : runner")
nL, nR = np.linalg.norm(rL), np.linalg.norm(rR)
for name, v in readers.items():
    al, be = np.linalg.solve(basis, pair(v))
    cL, cR = (v @ rL) / nL, (v @ rR) / nR
    P(f"   {name:82s} {al:+7.3f} {be:+8.3f} {np.degrees(np.arctan2(abs(be), abs(al))):6.1f}  | 1 : {cR / cL:+.2f}")
cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
P(f"   cosine between the belt's slow reading vector and the uniform total over its eight places: {cos(belt_slow, belt_uniform):+.3f}")
P(f"   share of each plane pattern's squared length on the comparators + neuron 2: level {np.sum(rL[iC]**2) / np.sum(rL**2):.2f}, runner {np.sum(rR[iC]**2) / np.sum(rR**2):.2f};"
  f" cosine between the two patterns restricted to those five neurons: {cos(rL[iC], rR[iC]):+.3f}; restricted to the belt: {cos(rL[iB], rR[iB]):+.3f}")

P("   What each threshold reads from the belt, per unit of remembered value on the place that is 2..9 steps old (weights only: -W[n, belt]/w_n G^-1 x 61.8):")
Ginv = np.linalg.inv(G)
for k in (4, 7, 6, 8, 1):
    P(f"      threshold of neuron {k}: " + " ".join(f"{v:+.3f}" for v in (-W[k, BELT] / w[k]) @ Ginv * 61.8) + f"   (sum {np.sum((-W[k, BELT] / w[k]) @ Ginv * 61.8):+.3f})")
P("      neuron 2 / 17.6:         " + " ".join(f"{v:+.3f}" for v in (W[2, BELT] / 17.6) @ Ginv * 61.8) + f"   (sum {np.sum((W[2, BELT] / 17.6) @ Ginv * 61.8):+.3f})")

# ---------------------------------------------------------------- B: states
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1251
n = 150_000
rng = np.random.default_rng(SEED)
X = sample(n, seed=SEED)
tt = rng.integers(4, 9, n)
H = np.zeros((n, 11, 16))
h = np.zeros((n, 16))
for k in range(10):
    h = step(h, X[:, k])
    H[:, k + 1] = h
idx = np.arange(n)
h0, h1, xt = H[idx, tt], H[idx, tt + 1], X[idx, tt]
Xm = np.where(np.arange(10)[None] < tt[:, None], X, -np.inf)
order = np.argsort(-Xm, 1)
pM, pS, pT = order[:, 0], order[:, 1], order[:, 2]
M, S, T3 = Xm[idx, pM], Xm[idx, pS], Xm[idx, pT]
aM, aS = tt - pM, tt - pS
lv0 = levels(h0)
lv1 = levels(h1, claimed=False)
top, F, top1, F1 = lv0["L4"], lv0["L5"], lv1["L4"], lv1["L5"]
rmax = lv0["C"][idx, aM - 1]
keep = (M > 0) & (S > 0.2 * M) & np.isfinite(F) & np.isfinite(top)
P("")
P(f"B. {n} N(0,1) sequences, one state each: before x_t, t = 4..8.  Kept (S > 0.2 M, levels found): {keep.sum()}.  Units of M unless said.")
P(f"   top - M: {q((top - M)[keep] / M[keep])}   (S - F)/M: {q((S - F)[keep] / M[keep])}   F/S: {q((F / S)[keep])}")


def left(y, cols, const=True):
    Xd = np.column_stack(([np.ones(len(y))] if const else []) + list(cols))
    b = np.linalg.lstsq(Xd, y, rcond=None)[0]
    return b, np.sum((y - Xd @ b) ** 2)


k1 = keep & (aM >= 2) & (aS >= 2) & np.isfinite(rmax)
y, s_, f_ = rmax[k1] / M[k1], S[k1] / M[k1], F[k1] / M[k1]
tot = np.sum((y - y.mean()) ** 2)
P("")
P(f"B1. The maximum's remembered value r (both top inputs 2+ steps old, {k1.sum()} states).  r - S: {q(y - s_)}  sd {np.std(y - s_):.3f};   r - F: {q(y - f_)}  sd {np.std(y - f_):.3f}")
for name, cols in (("r/M = c + b S/M", [s_]), ("r/M = c + b F/M", [f_]), ("r/M = c + b S/M + d F/M", [s_, f_])):
    b, rss = left(y, cols)
    P(f"    {name:26s} coefficients {np.round(b, 3)}   variance left {rss / tot:.3f}")
P(f"    r/M = S/M + c: variance left {np.var(y - s_) / np.var(y):.3f};   r/M = F/M + c: {np.var(y - f_) / np.var(y):.3f}")

# lone-maximum profiles
hl = np.zeros((1, 16)); xs = np.zeros(10); xs[0] = 1; states = []
for k in range(9):
    hl = step(hl, xs[[k]]); states.append(hl[0].copy())
lone = levels(np.array(states), claimed=False)                 # row a-1: the maximum is a steps before the next input
th = {4: top, 7: lv0["L7"], 6: lv0["L6"], 8: lv0["L8"], 1: lv0["L1"]}
P("")
P("B2. Thresholds by age a of the maximum (1..8).  Variance left, raw input units | divided by M first.  p, K, coefficients fitted per age unless 'lone'.")
models = ["S + p(M-S), p lone", "S + p(M-S)", "F + K(top-F)", "F + K(M-F)", "free M, S", "free top, F", "free M, F", "free M, S, F"]
P("    neuron " + "".join(f"{m:>22s}" for m in models))
gam = {}
for nrn, v in th.items():
    line = f"    {nrn:5d}  "
    ok = keep & np.isfinite(v) & (aM <= 8)
    res = {m: [0.0, 0.0] for m in models}
    for ver in (0, 1):
        sc = np.ones(n) if ver == 0 else M
        Y, Mm, Ss, Ff, Tt = v / sc, M / sc, S / sc, F / sc, top / sc
        for a in range(1, 9):
            g = ok & (aM == a)
            yy, m_, s2, f2, t2 = Y[g], Mm[g], Ss[g], Ff[g], Tt[g]
            pl = lone[f"L{nrn}"][a - 1]
            res[models[0]][ver] += np.sum((yy - s2 - pl * (m_ - s2)) ** 2)
            res[models[1]][ver] += left(yy - s2, [m_ - s2], const=False)[1]
            res[models[2]][ver] += left(yy - f2, [t2 - f2], const=False)[1] if nrn != 4 else np.nan
            res[models[3]][ver] += left(yy - f2, [m_ - f2], const=False)[1]
            res[models[4]][ver] += left(yy, [m_, s2], const=False)[1]
            res[models[5]][ver] += left(yy, [t2, f2], const=False)[1] if nrn != 4 else np.nan
            res[models[6]][ver] += left(yy, [m_, f2], const=False)[1]
            b, rss = left(yy, [m_, s2, f2], const=False)
            res[models[7]][ver] += rss
            if ver == 0:
                gam.setdefault(nrn, []).append(b)
        res["tot", ver] = np.sum((Y[ok] - Y[ok].mean()) ** 2)
    for m in models:
        line += f"   {100 * res[m][0] / res['tot', 0]:7.2f}% | {100 * res[m][1] / res['tot', 1]:6.2f}%"
    P(line)
    P("           rms error in units of M:   " + "   ".join(f"{m}: {np.sqrt(res[m][1] / ok.sum()):.3f}" for m in models) + f"   (sd of theta/M: {np.sqrt(res['tot', 1] / ok.sum()):.3f})")
P("    free fit theta = a M + b S + c F, by age 1..8:  (a, b, c)")
for nrn in th:
    P(f"    {nrn:5d}  " + "  ".join("(%+.2f %+.2f %+.2f)" % tuple(b) for b in gam[nrn]))
P("    lone-maximum profile p_n(a), a = 1..9: " + "; ".join(f"{k}: " + " ".join(f"{v:.2f}" for v in lone[f'L{k}']) for k in (4, 7, 6, 8, 1)))

# B3: how the floor and the top move
P("")
P("B3. One step: F' and top' are the levels after x_t.  d = change in units of M (the maximum before x_t).")
ok = keep & np.isfinite(F1) & np.isfinite(top1)
kinds = {"below the floor": ok & (xt < F),
         "between floor and runner-up": ok & (xt >= F) & (xt < S),
         "between runner-up and top": ok & (xt >= np.maximum(S, F)) & (xt < top),
         "above the top": ok & (xt >= top)}
for name, g in kinds.items():
    dF, dT = (F1 - F)[g] / M[g], (top1 - top)[g] / M[g]
    P(f"    {name:28s} {g.sum():6d} states ({g.sum() / ok.sum():.3f})   floor: {q(dF)} sd {np.std(dF):.3f}   top: {q(dT)} sd {np.std(dT):.3f}")
for name in ("between floor and runner-up", "between runner-up and top"):
    g = kinds[name] & ((xt - F) > 0.05 * M)
    rate = ((F1 - F) / (xt - F))[g]
    b = left((F1 - F)[g], [(xt - F)[g]], const=False)[0][0]
    P(f"    {name:28s} (x - F > 0.05 M, {g.sum()} states): (F' - F)/(x - F) {q(rate)}; least-squares rate {b:.3f}")
g = kinds["between floor and runner-up"] | kinds["between runner-up and top"]
g &= (xt - F) > 0.05 * M
P(f"    both together: (F' - F)/(x - F) {q(((F1 - F) / (xt - F))[g])}; least-squares rate {left((F1 - F)[g], [(xt - F)[g]], const=False)[0][0]:.3f}")
g = kinds["above the top"]
b, rss = left(F1[g], [top[g], xt[g]], const=False)
b2, rss2 = left(F1[g], [M[g], xt[g]], const=False)
P(f"    above the top ({g.sum()} states), in units of x_t: F' - (top - 0.16 x): {q((F1 - top + 0.16 * xt)[g] / xt[g])} sd {np.std((F1 - top + 0.16 * xt)[g] / xt[g]):.3f};"
  f"  free F' = {b[0]:.3f} top {b[1]:+.3f} x;  F' = {b2[0]:.3f} M_old {b2[1]:+.3f} x;  top' - x: {q((top1 - xt)[g] / xt[g])}")

# B4: the clock's radius
zc = h0[:, ORD] @ md.LEFT["clock"]
rad = np.abs(zc)
P("")
P("B4. Radius of the clock coordinate (maximum 2+ steps old), fitted per age of the maximum; variance left raw | divided by M first")
ok = keep & (aM >= 2) & (aM <= 8)
forms = {"k (M - S)": lambda m_, s2, f2, t2: [m_ - s2], "k (top - F)": lambda m_, s2, f2, t2: [t2 - f2], "k (M - F)": lambda m_, s2, f2, t2: [m_ - f2],
         "free M, S": lambda m_, s2, f2, t2: [m_, s2], "free top, F": lambda m_, s2, f2, t2: [t2, f2], "free M, F": lambda m_, s2, f2, t2: [m_, f2],
         "free M, S, F": lambda m_, s2, f2, t2: [m_, s2, f2]}
for name, fn in forms.items():
    lineparts = []
    for ver in (0, 1):
        sc = np.ones(n) if ver == 0 else M
        Y, Mm, Ss, Ff, Tt = rad / sc, M / sc, S / sc, F / sc, top / sc
        rss = sum(left(Y[g], fn(Mm[g], Ss[g], Ff[g], Tt[g]), const=False)[1] for g in (ok & (aM == a) for a in range(2, 9)))
        lineparts.append(100 * rss / np.sum((Y[ok] - Y[ok].mean()) ** 2))
    P(f"    {name:14s} {lineparts[0]:6.2f}% | {lineparts[1]:6.2f}%")
bb = [left(rad[ok & (aM == a)], [M[ok & (aM == a)], S[ok & (aM == a)], F[ok & (aM == a)]], const=False)[0] for a in range(2, 9)]
P("    free radius = a M + b S + c F by age 2..8 (in the mode's own scale): " + "  ".join("(%+.2f %+.2f %+.2f)" % tuple(b) for b in bb))

# B5: the two block numbers on real states
Nc = h0[:, ORD] @ core_slow
Nb = h0[:, ORD] @ belt_slow
Nu = h0[:, ORD] @ belt_uniform
P("")
P("B5. The two block numbers on real states (maximum 2+ steps old).  N_core = slow coordinate of comparators + neuron 2 read from them alone;")
P("    N_belt = the belt's slow total read from the belt alone; N_places = the belt's eight places added up.  Fits without constant; variance left (raw).")
ok = keep & (aM >= 2)
for name, v in (("N_core", Nc), ("N_belt", Nb), ("N_places", Nu)):
    t0 = np.sum((v[ok] - v[ok].mean()) ** 2)
    parts = []
    for lab, cols in (("top", [top]), ("F", [F]), ("top, F", [top, F]), ("M, S", [M, S]), ("M, S, F", [M, S, F])):
        b, rss = left(v[ok], [c[ok] for c in cols], const=False)
        parts.append(f"{lab}: {100 * rss / t0:5.1f}% {np.round(b / np.abs(b).max(), 2)}")
    P(f"    {name:9s} " + "   ".join(parts))
b, rss = left(F[ok], [top[ok], Nb[ok]], const=False)
P(f"    floor = a top + b N_belt: a = {b[0]:.3f}, variance of F left {100 * rss / np.sum((F[ok] - F[ok].mean()) ** 2):.1f}%;  floor = a top alone: {100 * left(F[ok], [top[ok]], const=False)[1] / np.sum((F[ok] - F[ok].mean()) ** 2):.1f}%;"
  f"  floor = a M + b S: {100 * left(F[ok], [M[ok], S[ok]], const=False)[1] / np.sum((F[ok] - F[ok].mean()) ** 2):.1f}%")
for lab, v in (("top - F", top - F), ("M - S", M - S), ("M - r_max", M - rmax)):
    g = ok & np.isfinite(v)
    P(f"    correlation of N_belt with {lab}: {np.corrcoef(Nb[g], v[g])[0, 1]:+.3f}; divided by M first: {np.corrcoef(Nb[g] / M[g], v[g] / M[g])[0, 1]:+.3f}")

# ---------------------------------------------------------------- C: functional cuts
def proj(name):
    Pm = np.outer(md.RIGHT[name], md.LEFT[name])
    return 2 * Pm.real if md.IS_COMPLEX[name] else Pm.real


I13 = np.eye(13)
assert np.abs(sum(proj(nm) for nm in md.NAMES) - I13).max() < 1e-9
tape = sum(proj(nm) for nm in ("h2", "alt", "h3", "short"))
sharp = sum(proj(nm) for nm in ("h2", "alt", "h3"))
Pi_slow = np.real(np.outer(V_s[:, ks], L_s[ks]))
kp = [k for k in range(8) if abs(abs(lam_s[k]) - 0.815) < 0.01]
Pi_pair = np.real(sum(np.outer(V_s[:, k], L_s[k]) for k in kp))
nC = 100_000
XC = sample(nC, seed=1252)
truth = np.argsort(XC, 1)[:, -2]


def run(Wm):
    hh = np.zeros((nC, 16))
    for k in range(10):
        hh = np.maximum(hh @ Wm.T + XC[:, k, None] * w, 0)
    return (hh @ U.T).argmax(1)


def hide_modes(rows, Pm):
    Wm = W.copy(); Wm[np.ix_(rows, ORD)] = W[np.ix_(rows, ORD)] @ (I13 - Pm); return Wm


def belt_through(rows, Pi):
    Wm = W.copy(); Wm[np.ix_(rows, BELT)] = W[np.ix_(rows, BELT)] @ Pi; return Wm


base = run(W)
R5, R6 = [1, 6, 7, 8, 4], [1, 6, 7, 8, 4, 2]
arms = [("network", W)]
for nm, rows in (("1, 6, 7, 8, 4", R5), ("1, 6, 7, 8, 4, 2", R6)):
    arms += [(f"{nm} do not receive the tape (7 numbers)", hide_modes(rows, tape)),
             (f"{nm} do not receive the 0.735 pair", hide_modes(rows, proj("short"))),
             (f"{nm} do not receive h2, alt, h3", hide_modes(rows, sharp)),
             (f"{nm} do not receive the eight belt neurons", belt_through(rows, np.zeros((8, 8)))),
             (f"{nm} receive from the belt only its slow total", belt_through(rows, Pi_slow)),
             (f"{nm} receive from the belt its slow total and its 0.815 pair", belt_through(rows, Pi_slow + Pi_pair)),
             (f"{nm} receive from the belt everything but its slow total", belt_through(rows, np.eye(8) - Pi_slow))]
Wm = W.copy(); Wm[np.ix_(R6, BELT + [5, 9])] = 0
arms.append(("1, 6, 7, 8, 4, 2 receive nothing from the belt, neuron 5 or neuron 9", Wm))
P("")
P(f"C. {nC} N(0,1) sequences: accuracy | share of answers that differ from the network's")
for name, Wm in arms:
    ans = run(Wm)
    P(f"    {name:74s} {np.mean(ans == truth):.3f} | {np.mean(ans != base):.3f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / ("juniper_21_plane.txt" if SEED == 1251 else f"juniper_21_plane_seed{SEED}.txt")).write_text(txt + "\n", encoding="utf-8")
