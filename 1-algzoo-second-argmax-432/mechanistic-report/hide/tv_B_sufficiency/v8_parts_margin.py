"""V8. Two last checks.  Population: quiet states at steps 3..9 of 40,000 N(0,1) sequences (seed 81), K = 2 donors.
 (1) Which PART of the state has to come from the recipient?  The state is split exactly into four pieces:
     tape (alt, short, h2, h3), fast (trans, echo), slow (level, runner, clock), pulse (units 4, 5, 9).
     A hybrid takes the named pieces from a donor and everything else from the recipient; the run then continues with
     the recipient's later inputs.  Donors: an unrelated quiet state of the same step (rescaled to the recipient's M),
     a redraw with V0 fixed, a redraw with the contenders (c = 0.75) fixed, a redraw with the contenders and all inputs
     of age >= 2 fixed (so only non-contenders of age 0, 1 differ).
     If the tape's dependence on the newest inputs is cancelled by the fast modes, "tape + fast" from the donor must
     change far fewer answers than "tape" alone.  This could fail.
 (2) Claim 4: answer-change rate of the contender tape transplant by decile of the margin of the unswapped answer
     (top logit minus second logit at the end of the run, in units of the final maximum).
Run:  python -B v8_parts_margin.py > v8_parts_margin.txt"""
from vb import *

P = Pop(40_000, seed=81)
N, K = P.n, 2
q9 = P.t == 9
PROJ = dict(tape=P_TAPE, fast=projector(["trans", "echo"]), slow=projector(["level", "runner", "clock"]))
assert np.abs(sum(PROJ.values()) - np.eye(13)).max() < 1e-9


def piece(h, name):
    out = np.zeros_like(h)
    if name == "pulse":
        out[:, [4, 5, 9]] = h[:, [4, 5, 9]]
    else:
        out[:, o] = h[:, o] @ PROJ[name].T
    return out


def same_step(rng):
    perm = np.arange(N)
    for t in np.unique(P.t):
        i = np.flatnonzero(P.t == t)
        perm[i] = rng.permutation(i)
    return P.xr[perm], None


SETS = [("tape",), ("fast",), ("slow",), ("pulse",), ("tape", "fast"), ("tape", "fast", "pulse"), ("slow", "pulse"),
        ("fast", "pulse"), ("fast", "slow", "pulse"), ("tape", "fast", "slow", "pulse")]
DONORS = [("unrelated quiet state, same step", same_step), ("V0 fixed", V(P)), ("contenders 0.75 fixed", V(P, contenders(0.75))),
          ("contenders 0.75 + ages >= 2 fixed", V(P, contenders(0.75), ages(range(2, 10)))),
          ("contenders 0.75 + ages 0, 1 fixed", V(P, contenders(0.75), ages([0, 1])))]
print(f"{N} quiet states from 40000 sequences (seed 81); {int(q9.sum())} at t = 9; unswapped accuracy {100 * np.mean(P.ans == P.truth):.2f}%\n")
print("(1) answer changed %: all steps / t = 9 only [clipped at zero, t = 9].  Pieces taken from the donor:")
print(f"{'donor':36s} | " + " | ".join(f"{'+'.join(s):>22s}" for s in SETS))
own = {n: piece(P.h, n) for n in ("tape", "fast", "slow", "pulse")}
keep = {}
for name, sampler in DONORS:
    rng = np.random.default_rng(8)
    chg, clip = np.zeros((len(SETS), N)), np.zeros((len(SETS), N))
    for _ in range(K):
        xk, _ = sampler(rng)
        hk = fwd(xk)
        hk = hk * (P.M / xk.max(1))[:, None]
        don = {n: piece(hk, n) for n in own}
        for i, s in enumerate(SETS):
            hyb = P.h + sum(don[n] - own[n] for n in s)
            chg[i] += finish(hyb, P.x, P.t) != P.ans
            clip[i] += finish(np.maximum(hyb, 0), P.x, P.t) != P.ans
    keep[name] = chg / K
    print(f"{name:36s} | " + " | ".join(f"{100 * chg[i].mean() / K:5.2f} /{100 * chg[i][q9].mean() / K:5.2f} [{100 * clip[i][q9].mean() / K:5.2f}]" for i in range(len(SETS))), flush=True)

# ------------------------------------------------------------------ 2
def final_logits(h, x, t):
    out = np.empty((len(h), 10))
    for tt in np.unique(t):
        q = t == tt
        out[q] = fwd(x[q, tt + 1:], h[q]) @ U.T
    return out


Lg = np.sort(final_logits(P.h, P.x, P.t), 1)
margin = (Lg[:, -1] - Lg[:, -2]) / P.x.max(1)
edges = np.quantile(margin, np.linspace(0, 1, 11))
k = np.clip(np.digitize(margin, edges[1:-1]), 0, 9)
print("\n(2) answer changed % by decile of the margin of the unswapped answer (top minus second logit, / final maximum)")
print("    decile upper edge                    " + " ".join(f"{e:7.1f}" for e in edges[1:]))
for name in ("V0 fixed", "contenders 0.75 fixed", "contenders 0.75 + ages 0, 1 fixed"):
    for i, lab in ((0, "tape"), (4, "tape + fast"), (9, "whole state")):
        print(f"    {name[:24]:24s} {lab:12s} " + " ".join(f"{100 * keep[name][i][k == j].mean():7.2f}" for j in range(10)))
