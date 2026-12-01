"""v10: FUNCTIONAL tests where the investigator gave only R2 or AUC.  My own code, seed 1010, numpy only.
Quiet final states of 600,000 N(0,1) sequences.  Transplant = rest of the recipient + tape of a real donor, the donor's
tape scaled by M_rec / M_don.  'kept' = the network's answer is the same as the recipient's untouched answer.
E. Is S/M functionally in the tape?  Donor = random other state with the same (a_M, a_S, a_T); answers kept, by the mismatch
   |S/M of donor - S/M of recipient| (rows) and the mismatch of the third's distance |(S-T+)/M don - rec| (columns).
   If the tape did not depend on S/M in a way the readout uses, the rows would not differ.
F. Is the third functionally in the tape?  Donor = random other state with the same (a_M, a_S) and a DIFFERENT a_T (>= 2,
   and not at the recipient's top-two positions).  Does the network then answer the donor's third position?  Split by how
   close the donor's third is to its runner-up.  Control: the same question for a random other old position.
G. nested tables for c/M at t = 9, fitted on the first 75% of the states: share of variance explained on the test states with
   M above its 5% quantile (the tails of c/M make the plain version sample-dependent, see v7b):
   classes (a_M, a_S) | + S/M | classes (a_M, a_S, a_T) | + S/M | + S/M, T+/M
Output: v10_transplant_dose.txt"""
from vcommon import *

out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(600_000, 1010)
M, S, T3, aM, aS, aT, pM, pS, pT = (st[k] for k in ("M", "S", "T", "aM", "aS", "aT", "pM", "pS", "pT"))
B = len(x); rng = np.random.default_rng(2); c = tape_coords(h); a0 = answer(h); r = S / M; Tp = np.maximum(T3, 0); gap = (S - Tp) / M
out(f"quiet final states {B} of 600000 (seed 1010); untouched answer = runner-up {np.mean(a0 == pS):.3f}")


def neighbour(group, key):
    """for each state the next state in the order of `key` within its group (the previous one for the last of a group)."""
    o = np.lexsort((key, group)); g = group[o]; nxt = np.r_[g[1:] == g[:-1], False]; prv = np.r_[False, g[1:] == g[:-1]]
    d = np.empty(len(o), int); d[o] = np.where(nxt, np.roll(o, -1), np.roll(o, 1)); ok = np.empty(len(o), bool); ok[o] = nxt | prv
    return d, ok


swap = lambda d: set_tape(h, c[d] * (M / M[d])[:, None])
g2, g3 = aM * 10 + aS, aM * 100 + aS * 10 + aT

out("\nE. donor with the same (a_M, a_S, a_T): share of answers kept (n), by |difference of S/M| (rows) and |difference of (S-T+)/M| (columns)")
d, ok = neighbour(g3, rng.random(B)); a = answer(swap(d)); kept = a == a0
dS, dG = np.abs(r[d] - r), np.abs(gap[d] - gap)
edges = [0, 0.05, 0.15, 0.3, 9]; lab = ["< 0.05", "0.05-0.15", "0.15-0.3", "> 0.3"]
out(f"   all {kept[ok].mean():.3f} (n {ok.sum()});  recipient's untouched answer right: {kept[ok & (a0 == pS)].mean():.3f}, wrong: {kept[ok & (a0 != pS)].mean():.3f}")
out(f"   {'S/M mismatch':14s}" + "".join(f"{'third: ' + l:>24s}" for l in lab) + f"{'all':>18s}")
for i in range(4):
    ks = ok & (dS >= edges[i]) & (dS < edges[i + 1])
    row = "".join(f"{kept[k].mean():14.3f} ({k.sum():6d})" for j in range(4) for k in [ks & (dG >= edges[j]) & (dG < edges[j + 1])])
    out(f"   {lab[i]:14s}{row}{kept[ks].mean():9.3f} ({ks.sum():6d})")
out(f"   {'all':14s}" + "".join(f"{kept[k].mean():14.3f} ({k.sum():6d})" for j in range(4) for k in [ok & (dG >= edges[j]) & (dG < edges[j + 1])]))
both = ok & (dS < 0.05) & (dG < 0.05)
out(f"   both mismatches < 0.05: kept {kept[both].mean():.3f}, answer = runner-up {np.mean((a == pS)[both]):.3f} (untouched on the same states {np.mean((a0 == pS)[both]):.3f}); "
    f"share with a unit < -0.01 M {np.mean(swap(d)[both].min(1) < -0.01 * M[both]):.3f}")

out("\nF. donor with the same (a_M, a_S) and a different third's age (>= 2): where does the answer go?")
dd = rng.integers(0, B, B)
for _ in range(300):
    bad = (g2[dd] != g2) | (aT[dd] == aT) | (aT[dd] < 2)
    if not bad.any(): break
    dd[bad] = rng.integers(0, B, bad.sum())
okF = ~bad; a = answer(swap(dd)); gd = ((S - T3) / M)[dd]; gr = (S - T3) / M
ctl = (pT[dd] + rng.integers(1, 8, B)) % 8                               # control: another old position (index 0..7), not the donor's third
for _ in range(50):
    bc = (ctl == pT[dd]) | (ctl == pS) | (ctl == pM) | (ctl == pT)
    if not bc.any(): break
    ctl[bc] = rng.integers(0, 8, bc.sum())
okF &= ~bc
out("   donor's third within ... of its runner-up |      n | answer = runner-up | = donor's third position | = recipient's third position | = control position | untouched: = runner-up | = recipient's third")
for nm, k in (("all", okF), ("< 0.02 M", okF & (gd < .02)), ("0.02-0.05 M", okF & (gd >= .02) & (gd < .05)), ("0.05-0.1 M", okF & (gd >= .05) & (gd < .1)),
              ("0.1-0.2 M", okF & (gd >= .1) & (gd < .2)), ("0.2-0.4 M", okF & (gd >= .2) & (gd < .4)), ("> 0.4 M", okF & (gd >= .4)),
              ("< 0.05 M, recipient's third > 0.2 M below", okF & (gd < .05) & (gr > .2))):
    out(f"   {nm:42s} {k.sum():6d} | {np.mean((a == pS)[k]):.3f} | {np.mean((a == pT[dd])[k]):.3f} | {np.mean((a == pT)[k]):.3f} | {np.mean((a == ctl)[k]):.3f} | "
        f"{np.mean((a0 == pS)[k]):.3f} | {np.mean((a0 == pT)[k]):.3f}")

out("\nG. nested tables for c/M at t = 9: share of the variance explained on the test states with M above its 5% quantile")
tr = np.arange(B) < int(0.75 * B); te = ~tr & (M > np.quantile(M, 0.05)); cm = c / M[:, None]; var = cm[tr].var(0)


def classes(group, V):
    X = np.column_stack([np.ones(B)] + V); p = np.full(cm.shape, np.nan)
    o = np.argsort(group, kind="stable"); cut = np.flatnonzero(np.r_[True, group[o][1:] != group[o][:-1], True])
    for i, j in zip(cut[:-1], cut[1:]):
        k = o[i:j]; t = k[tr[k]]
        if len(t) >= 40: p[k] = X[k] @ np.linalg.lstsq(X[t], cm[t], rcond=None)[0]
    return p


ev = lambda p: 1 - (((cm - p)[te] ** 2).mean(0) / var).mean()
tabs = {"(a_M, a_S)": (g2, []), "(a_M, a_S) + S/M": (g2, [r]), "(a_M, a_S, a_T)": (g3, []), "(a_M, a_S, a_T) + S/M": (g3, [r]), "(a_M, a_S, a_T) + S/M, T+/M": (g3, [r, Tp / M]),
        "a_S alone": (aS, []), "a_M alone": (aM, []), "a_T alone": (aT, [])}
for nm, (g, V) in tabs.items():
    p = classes(g, V); fb = np.isnan(p[:, 0])
    if fb.any(): p[fb] = classes(g2, V[:1])[fb]
    out(f"   {nm:30s} {ev(p):.3f}   per coordinate (alt, Re/Im short, Re/Im h2, Re/Im h3): " + " ".join(f"{v:.2f}" for v in 1 - ((cm - p)[te] ** 2).mean(0) / var))
