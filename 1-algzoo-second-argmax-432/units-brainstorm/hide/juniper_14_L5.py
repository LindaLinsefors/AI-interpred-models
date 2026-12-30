"""Juniper, 2026-12-30 (units brainstorm, round 3). Where does neuron 5's level L5 sit: at 0.74 S, or at the third?

L5 = the value of the next input above which neuron 5 fires one step later.  M > S > T = the three largest inputs so
far (T+ = max(T, 0); negative values count as 0).
Why I ask: the sum over height slices reproduced the entry rule (juniper_13), which needs an unmarked newest input
to get no credit in the slices that hold one or two marks and full credit in those with three or more.  That would
put L5 at the THIRD largest value, with 0.74 S only the typical ratio of third to second.
Guess before running: L5 = T+ + phi (S - T+) with phi mostly between 0 and 0.4, and a fit of L5/M on S/M and T+/M
gives a larger coefficient on T+ than on S, with R2 above 0.9.  It fails if the coefficient on S is the larger one.
Output: juniper_14_L5.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, levels, sample, step

n = 60_000
X = sample(n, seed=1244)
out = []
P = out.append
rec = []
h = np.zeros((n, 16))
for t in range(10):
    if t >= 4:
        hist = X[:, :t]
        order = np.argsort(-hist, 1)
        srt = np.take_along_axis(hist, order, 1)
        lv = levels(h, claimed=False)
        rec.append(dict(t=np.full(n, t), M=srt[:, 0], S=srt[:, 1], T=np.maximum(srt[:, 2], 0), Q=np.maximum(srt[:, 3], 0),
                        aM=t - order[:, 0], aS=t - order[:, 1], aT=t - order[:, 2], L5=lv["L5"], xs=lv["xstar"]))
    h = step(h, X[:, t])
R = {k: np.concatenate([r[k] for r in rec]) for k in rec[0]}
ok = (R["S"] > 0.2 * R["M"]) & np.isfinite(R["L5"])
M, S, T, Q, L5 = (R[k][ok] for k in ("M", "S", "T", "Q", "L5"))
aM, aS, aT, tt = (R[k][ok] for k in ("aM", "aS", "aT", "t"))


def q(v):
    v = v[np.isfinite(v)]
    return f"{np.median(v):6.3f} [{np.quantile(v, 0.1):6.3f}, {np.quantile(v, 0.9):6.3f}]"


def fit(cols, y, names):
    A = np.c_[cols]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((y - A @ coef) ** 2).mean() / y.var()
    return "  ".join(f"{nm} {c:+.3f}" for nm, c in zip(names, coef)) + f"   R2 {r2:.3f}   sd of residual {np.std(y - A @ coef):.3f}"


P(f"{ok.sum()} states before steps 4..9 with S > 0.2 M.  Everything divided by M.")
P("fits of L5/M:")
P("   on S/M only:            " + fit(np.c_[S / M], L5 / M, ["S"]))
P("   on T+/M only:           " + fit(np.c_[T / M], L5 / M, ["T+"]))
P("   on S/M and T+/M:        " + fit(np.c_[S / M, T / M], L5 / M, ["S", "T+"]))
P("   on S/M, T+/M, 4th+/M:   " + fit(np.c_[S / M, T / M, Q / M], L5 / M, ["S", "T+", "4th+"]))
P("   on S/M, T+/M, 1:        " + fit(np.c_[S / M, T / M, np.ones(len(M))], L5 / M, ["S", "T+", "1"]))
quiet = (aM >= 3) & (aS >= 3) & (aT >= 3)
P(f"   quiet states (top three all at least 3 steps old, {quiet.sum()}):")
P("   on S/M and T+/M:        " + fit(np.c_[S / M, T / M][quiet], (L5 / M)[quiet], ["S", "T+"]))
P("   on S/M, T+/M, 4th+/M:   " + fit(np.c_[S / M, T / M, Q / M][quiet], (L5 / M)[quiet], ["S", "T+", "4th+"]))
P("")
wide = (S - T) > 0.15 * M
phi = ((L5 - T) / (S - T))[wide]
P(f"phi = (L5 - T+) / (S - T+), states with S - T+ > 0.15 M ({wide.sum()}): {q(phi)}")
P("   by age of the maximum:   " + "  ".join(f"{a}: {np.median(phi[aM[wide] == a]):.2f}" for a in range(1, 10) if (aM[wide] == a).sum() > 200))
P("   by age of the runner-up: " + "  ".join(f"{a}: {np.median(phi[aS[wide] == a]):.2f}" for a in range(1, 10) if (aS[wide] == a).sum() > 200))
P("   by age of the third:     " + "  ".join(f"{a}: {np.median(phi[aT[wide] == a]):.2f}" for a in range(1, 10) if (aT[wide] == a).sum() > 200))
P("   by the newest of the three ages (steps since the top three last changed): "
  + "  ".join(f"{a}: {np.median(phi[np.minimum(np.minimum(aM, aS), aT)[wide] == a]):.2f}" for a in range(1, 8)
              if (np.minimum(np.minimum(aM, aS), aT)[wide] == a).sum() > 200))
P("")
P("L5 against the third and the runner-up, in units of M: median [10%, 90%]")
P(f"   L5 - T+: {q((L5 - T) / M)}      S - L5: {q((S - L5) / M)}      L5/S: {q(L5 / S)}      T+/S: {q(T / S)}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_14_L5.txt").write_text(txt + "\n", encoding="utf-8")
