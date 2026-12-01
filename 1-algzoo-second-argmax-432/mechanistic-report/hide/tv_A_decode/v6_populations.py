"""v6: the a_S decoder on OTHER POPULATIONS, my own code.
A. All steps: quiet states of t = 3..9 pooled (150,000 N(0,1) sequences, seed 606; the first 112,500 sequences train),
   one linear decoder that is not told t, accuracy per step.  Sources T = c/|c|, Tn = c/|h|, R = rest/|rest|, F = h/|h|.
B. ATTACK, non-quiet states.  Final states (t = 9) of 400,000 sequences (seed 607) with S > 0, in four groups:
       quiet                 a_M >= 2, a_S >= 2
       new maximum           a_M in {0, 1}, a_S >= 2   (the runner-up is the overtaken maximum, the third is the old runner-up)
       new runner-up         a_S in {0, 1}, a_M >= 2   (the third is the old runner-up)
       both recent           a_M, a_S in {0, 1}
   B1. decoders of a_S (10 classes) trained on ALL these states: tape linear, tape flexible, full state linear; by group.
   B2. the decoder trained on QUIET states only (linear, classes 2..9) applied to the other groups (states with a_T >= 2):
       does it name the present runner-up's age, or the old runner-up's age (now the third)?
   If the tape followed the runner-up at once, B2 would name a_S in the 'new maximum' group.
C. ATTACK, uniform inputs on [-1, 1] (200,000 sequences, seed 608): the linear decoder trained on N(0,1) quiet final states,
   scored on uniform quiet final states; and one trained and tested on uniform.
Output: v6_populations.txt"""
import time
from vcommon import *
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

out = Tee(__file__.replace(".py", ".txt"))
logit = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=400))


def feats(h):
    c, r = tape_coords(h), rest_coords(h)
    nc, nr, nh = (np.linalg.norm(a, axis=1, keepdims=True) for a in (c, r, h))
    pol = np.hstack([np.stack([np.hypot(c[:, 1 + 2 * j], c[:, 2 + 2 * j]) / nc[:, 0], np.arctan2(c[:, 2 + 2 * j], c[:, 1 + 2 * j])], 1) for j in range(3)])
    return {"T": c / nc, "Tn": c / nh, "R": r / nr, "F": h / nh, "Tflex": np.hstack([c / nc, pol])}


# ---------------------------------------------------------------- A
t0 = time.time()
x, H, seq, step, st, hq = pooled(150_000, 606)
F = feats(hq); tr = seq < 112_500
out(f"A. quiet states of t = 3..9 pooled: {len(seq)} (train {tr.sum()}, test {(~tr).sum()}); per step: " + ", ".join(f"t={t}: {(step == t).sum()}" for t in range(3, 10)))


def pooled_fit(src, y):
    hit = logit().fit(F[src][tr], y[tr]).predict(F[src][~tr]) == y[~tr]
    return [hit.mean()] + [hit[step[~tr] == t].mean() for t in range(3, 10)]


jobs = [(nm, s) for nm in ("aS", "aM") for s in ("T", "Tn", "R", "F")]
for (nm, s), r in zip(jobs, Parallel(n_jobs=8)(delayed(pooled_fit)(s, st[nm]) for nm, s in jobs)):
    out(f"   {nm} from {s:2s}: all {r[0]:.3f} | t = 3..9: " + " ".join(f"{v:.3f}" for v in r[1:]))
out("   majority class per step t = 3..9, a_S: " + " ".join(f"{np.bincount(st['aS'][~tr & (step == t)]).max() / (~tr & (step == t)).sum():.3f}" for t in range(3, 10)))
out(f"   ({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------- B
t0 = time.time()
x = sample(400_000, 607); h = run(x)[:, 9]; s9 = stats(x, 9); keep = s9["S"] > 0
x, h = x[keep], h[keep]; s9 = {k: v[keep] for k, v in s9.items()}
aM, aS, aT, pS = (s9[k] for k in ("aM", "aS", "aT", "pS"))
B = len(x); ntr = int(0.75 * B); te = np.arange(B) >= ntr; F = feats(h)
grp = {"quiet": (aM >= 2) & (aS >= 2), "new maximum": (aM <= 1) & (aS >= 2), "new runner-up": (aS <= 1) & (aM >= 2), "both recent": (aM <= 1) & (aS <= 1)}
out(f"\nB. final states with S > 0: {B} of 400000 (seed 607); train {ntr}, test {B - ntr}.  Shares: " + ", ".join(f"{k} {v.mean():.3f}" for k, v in grp.items()))
s_tape = tape13(tape_coords(h)) @ U[:, ORD].T
out("   reference (all states of each group):      " + " | ".join(f"{k}: network answers p_S {np.mean((answer(h) == pS)[v]):.3f}, top entry of the tape piece = p_S {np.mean((s_tape.argmax(1) == pS)[v]):.3f}" for k, v in grp.items()))


def b1(src, flex):
    m = HGC(max_iter=200, early_stopping=True, random_state=1) if flex else logit()
    n = 100_000 if flex else ntr
    return m.fit(F[src][:n], aS[:n]).predict(F[src][ntr:]) == aS[ntr:]


kinds = (("tape, linear", "T", False), ("tape, flexible (100k train)", "Tflex", True), ("full state, linear", "F", False))
out("   B1. decoders of a_S trained on all groups together, accuracy on the test states by group (majority class in brackets)")
out(f"       {'':30s}" + "".join(f"{k:>22s}" for k in grp) + f"{'all':>10s}")
out(f"       {'majority class':30s}" + "".join(f"{np.bincount(aS[te & v]).max() / (te & v).sum():22.3f}" for v in grp.values()) + f"{np.bincount(aS[te]).max() / te.sum():10.3f}")
for (nm, _, _), hit in zip(kinds, Parallel(n_jobs=3)(delayed(b1)(s, f) for _, s, f in kinds)):
    out(f"       {nm:30s}" + "".join(f"{hit[v[ntr:]].mean():22.3f}" for v in grp.values()) + f"{hit.mean():10.3f}")

q = grp["quiet"]
mq = logit().fit(F["T"][q & ~te], aS[q & ~te]); pred = mq.predict(F["T"])
out("   B2. linear decoder trained on QUIET states only (classes 2..9), applied to test states with a_T >= 2")
out("       group, split                    n | names a_S (present runner-up) | names a_T (old runner-up, now third) | names a_M")
for nm, k in (("quiet", q & (aT >= 2)), ("new maximum, a_M = 0", grp["new maximum"] & (aM == 0) & (aT >= 2)), ("new maximum, a_M = 1", grp["new maximum"] & (aM == 1) & (aT >= 2)),
              ("new runner-up, a_S = 0", grp["new runner-up"] & (aS == 0) & (aT >= 2)), ("new runner-up, a_S = 1", grp["new runner-up"] & (aS == 1) & (aT >= 2))):
    k = k & te
    out(f"       {nm:26s} {k.sum():7d} | {np.mean((pred == aS)[k]):.3f} | {np.mean((pred == aT)[k]):.3f} | {np.mean((pred == aM)[k]):.3f}")
out("   B3. is a recent runner-up in the tape at all?  decoders trained for these questions only (test accuracy, majority in brackets)")
recent = (aS <= 1).astype(int); nr_ = grp["new runner-up"]


def b3(src, flex, y, k):
    i = np.flatnonzero(k); a, b = i[i < ntr][:100_000 if flex else None], i[i >= ntr]
    m = HGC(max_iter=200, early_stopping=True, random_state=1) if flex else logit()
    return (m.fit(F[src][a], y[a]).predict(F[src][b]) == y[b]).mean(), np.bincount(y[b]).max() / len(b)


every = np.ones(B, bool)
qs = (("runner-up at most one step old? (all states)", recent, every), ("a_S = 0 or 1? (new runner-up group)", aS, nr_),
      ("age of the THIRD = old runner-up (new runner-up group, a_T >= 2)", aT, nr_ & (aT >= 2)))
rs = Parallel(n_jobs=9)(delayed(b3)(s, f, y, k) for _, y, k in qs for _, s, f in kinds)
for i, (nm, _, _) in enumerate(qs):
    out(f"       {nm:66s} " + " | ".join(f"{kn[0]} {rs[3 * i + j][0]:.3f}" for j, kn in enumerate(kinds)) + f"  ({rs[3 * i][1]:.3f})")
out(f"   ({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------- C
xn, hn, sn = quiet_final(400_000, 609); xu, hu, su = quiet_final(200_000, 608, "uniform")
Fn, Fu = feats(hn), feats(hu); nu = int(0.75 * len(xu))
m = logit().fit(Fn["T"], sn["aS"])
out(f"\nC. uniform inputs: quiet final states {len(xu)} of 200000 (seed 608)")
out(f"   linear decoder of a_S from c/|c| trained on {len(xn)} N(0,1) quiet final states (seed 609): accuracy on all uniform quiet final states {np.mean(m.predict(Fu['T']) == su['aS']):.3f}")
for src in ("T", "R", "F"):
    mu = logit().fit(Fu[src][:nu], su["aS"][:nu])
    out(f"   trained and tested on uniform (train {nu}, test {len(xu) - nu}), source {src}: {np.mean(mu.predict(Fu[src][nu:]) == su['aS'][nu:]):.3f}")
