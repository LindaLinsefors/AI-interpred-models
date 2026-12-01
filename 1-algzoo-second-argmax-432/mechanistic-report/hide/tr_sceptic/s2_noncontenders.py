"""s2: 'It does not store the other inputs' in the least favourable quiet final states.
A non-contender is an input with x_p <= 0.75 max(S_{p-1}, 0), so it can never be closer to the final runner-up than 0.75 S.
 (I)  ONE old non-contender is moved from far below (-M) to 0.5 and to 0.74 of max(S_{p-1}, 0) (just under the line);
      nothing else changes, the set of contenders stays the same.
 (II) all non-contenders redrawn once (N(0,1) truncated below their own line), split by S/M and by the gap to the third."""
from scipy.stats import norm

from sc import *
import tape_common as tc


def qs(v):
    return "  ".join(f"{q:.3f}" for q in np.quantile(v, [.25, .5, .75, .9, .99]))


x = sample(600_000, 76)
st = stats(x, 9)
q = st["quiet"]
x, st = x[q], sub(st, q)
n = len(x); ar = np.arange(n)
M, S, pS, pM = st["M"], st["S"], st["pS"], st["pM"]
Sprev = np.zeros((n, 10))
top1, top2 = np.full(n, -np.inf), np.full(n, -np.inf)
for p_ in range(10):
    Sprev[:, p_] = np.maximum(top2, 0)
    v = x[:, p_]
    top2 = np.where(v > top1, top1, np.maximum(top2, v)); top1 = np.maximum(top1, v)
thr = 0.75 * Sprev
cont = x > thr
print(f"{n} quiet final states; contenders per state {cont.sum(1).mean():.2f}; maximum and runner-up always contenders: {cont[ar, pM].all() and cont[ar, pS].all()}")
nrm = lambda a: np.sqrt((a ** 2).sum(1))
rng = np.random.default_rng(77)

# ---------------- (I) one non-contender moved
cand = ~cont & (Sprev > 0); cand[:, 8:] = False
ok = cand.any(1)
p = (rng.random((n, 10)) * cand).argmax(1)
xs, hs, Hs = {}, {}, {}
for lab, f in (("low", None), ("mid", 0.5), ("hi", 0.74)):
    xk = x.copy()
    xk[ar, p] = -M if f is None else f * Sprev[ar, p]
    xs[lab] = xk[ok]; Hs[lab] = run(xk[ok]); hs[lab] = Hs[lab][:, 9]
k = {kk: v[ok] for kk, v in st.items()}; pp = p[ok]; arr = np.arange(ok.sum())
late = (pp > k["pM"]) & (pp > k["pS"])                      # arrived after both: the line is 0.75 of the final runner-up
gap = (k["S"] - np.maximum(k["T"], 0)) / k["M"]
print(f"\n(I) one old non-contender moved from -M to f * max(S_(p-1), 0); {ok.sum()} states; it arrived after maximum and runner-up in {late.mean():.3f}")
for lab in ("mid", "hi"):
    cl, ch = tc.tape_coords(hs["low"]), tc.tape_coords(hs[lab])
    rel = nrm(ch - cl) / nrm(cl)
    u5 = Hs[lab][arr, pp + 1, 5] > 0
    aL, aHi = ans(hs["low"]), ans(hs[lab])
    hyb1, hyb2 = ans(hybrid(hs["low"], hs[lab])), ans(hybrid(hs[lab], hs["low"]))
    sl, sh = tape_scores(hs["low"]), tape_scores(hs[lab])
    fl, fh = hs["low"] @ U.T, hs[lab] @ U.T
    dT = ((sh[arr, pp] - sh[arr, k["pS"]]) - (sl[arr, pp] - sl[arr, k["pS"]])) / k["M"]
    dF = ((fh[arr, pp] - fh[arr, k["pS"]]) - (fl[arr, pp] - fl[arr, k["pS"]])) / k["M"]
    dx = (xs[lab][arr, pp] - xs["low"][arr, pp]) / k["M"]
    print(f"   f = {0.5 if lab == 'mid' else 0.74}:")
    for nm, mm in (("all", np.ones(ok.sum(), bool)), ("arrived after maximum and runner-up", late), ("arrived before one of them", ~late),
                   ("gap to third (S - T+)/M < 0.05", gap < .05), ("S/M < 0.3", k["S"] / k["M"] < .3), ("unit 5 fires one step later", u5), ("unit 5 silent", ~u5)):
        print(f"      {nm:38s} n = {mm.sum():6d}  unit 5 fires {u5[mm].mean():.3f}   |tape change|/|tape| quantiles 25 50 75 90 99 %: {qs(rel[mm])}"
              f"   network's answer changes {np.mean(aL[mm] != aHi[mm]):.4f}   rest(low)+tape(moved) changes answer {np.mean(hyb1[mm] != aL[mm]):.4f}"
              f"   rest(moved)+tape(low) {np.mean(hyb2[mm] != aHi[mm]):.4f}")
    print(f"      own entry minus runner-up's entry, change per unit change of the input (logits per unit): tape piece mean {np.mean(dT / dx):.2f}, full score {np.mean(dF / dx):.2f}"
          f"   (sd of the change: tape {dT.std():.2f} M, full {dF.std():.2f} M)")

# ---------------- (II) all non-contenders redrawn once
xr = np.where(cont, x, norm.ppf(rng.random((n, 10)) * norm.cdf(thr)))
s2 = stats(xr, 9)
assert (s2["pS"] == pS).all() and (s2["pM"] == pM).all()
h, hr = run(x)[:, 9], run(xr)[:, 9]
c, cr = tc.tape_coords(h) / M[:, None], tc.tape_coords(hr) / M[:, None]
d2 = ((c - cr) ** 2).sum(1) / 2
Vall = c.var(0).sum()
chg = ans(hybrid(h, hr)) != ans(h)
closest = np.where(~cont[:, :8], x[:, :8], -np.inf).max(1) / S
print(f"\n(II) all non-contenders redrawn once: tape variance explained by the contenders {1 - d2.mean() / Vall:.3f}; answers changed by the transplant {chg.mean():.3f}"
      f"  (V_all = {Vall:.1f})")
print("   stratum                                   share   explained (global V_all)   explained (V_all of the stratum)   answers changed   intact network right")
right = ans(h) == pS
gap = (S - np.maximum(st["T"], 0)) / M
strata = [(f"S/M in [{lo}, {hi})", (S / M >= lo) & (S / M < hi)) for lo, hi in ((0, .15), (.15, .3), (.3, .6), (.6, .85), (.85, 1.01))]
strata += [(f"closest old non-contender / S in [{lo}, {hi})", (closest >= lo) & (closest < hi)) for lo, hi in ((-99, 0), (0, .4), (.4, .6), (.6, .751))]
strata += [(f"(S - T+)/M in [{lo}, {hi})", (gap >= lo) & (gap < hi)) for lo, hi in ((0, .02), (.02, .1), (.1, 9))]
strata += [("number of contenders = 2", cont.sum(1) == 2), ("number of contenders >= 5", cont.sum(1) >= 5)]
for lab, m in strata:
    print(f"   {lab:42s} {m.mean():.3f}   {1 - d2[m].mean() / Vall:.3f}                      {1 - d2[m].mean() / c[m].var(0).sum():.3f}                              {chg[m].mean():.3f}             {right[m].mean():.3f}")
