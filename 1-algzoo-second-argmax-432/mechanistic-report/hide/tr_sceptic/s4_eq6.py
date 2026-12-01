"""s4: equation (6) of tape_v2.md, state by state.
   D_tape = s_tape[9-a] - s_tape[9-a_S]  ~  b (x - S) + offset,     D_rest likewise for the rest piece.
 (I)  intervention: in a quiet final state one old input (not maximum, not runner-up) is SET to S - d M, d = 0.01 .. 0.3,
      everything else fixed.  If the offset does not depend on the entry's own input, D_tape is a straight line in d
      with slope b in every single state.
 (II) natural states: old third within 0.1 M of the runner-up.  Offsets of tape piece and rest piece: are they opposite
      state by state (correlation), also inside one arrangement of ages (a, a_M, a_S) and after removing S/M?"""
from sc import *


def qs(v):
    return "  ".join(f"{q:7.1f}" for q in np.quantile(v, [.05, .25, .5, .75, .95]))


def pieces(h, p, pS):
    ar = np.arange(len(h))
    s, stp = h @ U.T, tape_scores(h)
    Dt = stp[ar, p] - stp[ar, pS]
    Df = s[ar, p] - s[ar, pS]
    return Dt, Df - Dt, Df


def resid(y, cell, Z=None):
    """residual of y after a separate mean (and linear fit on Z) per cell"""
    out = np.zeros_like(y)
    for c in np.unique(cell):
        m = cell == c
        if Z is None or m.sum() < 30:
            out[m] = y[m] - y[m].mean()
        else:
            X = np.column_stack([np.ones(m.sum())] + [z[m] for z in Z])
            out[m] = y[m] - X @ np.linalg.lstsq(X, y[m], rcond=None)[0]
    return out


def corr_report(label, ot, orr, cell, sm, extra):
    print(f"   {label}")
    for lab, a, b in (("raw", ot - ot.mean(), orr - orr.mean()),
                      ("inside an arrangement (a, a_M, a_S)", resid(ot, cell), resid(orr, cell)),
                      ("... and S/M removed (linear per arrangement)", resid(ot, cell, [sm]), resid(orr, cell, [sm])),
                      ("... and S/M, x_9/M, x_8/M removed", resid(ot, cell, [sm] + extra), resid(orr, cell, [sm] + extra))):
        print(f"      {lab:48s} sd tape offset {a.std():6.2f} M   sd rest offset {b.std():6.2f} M   sd of the sum {(a + b).std():6.2f} M"
              f"   correlation {np.corrcoef(a, b)[0, 1]:+.3f}   share of the tape offset's variance cancelled {1 - (a + b).var() / a.var():+.2f}")


x = sample(600_000, 74)
st = stats(x, 9)
q = st["quiet"]
x, st = x[q], sub(st, q)
n = len(x); ar = np.arange(n)
M, S, pS, pM = st["M"], st["S"], st["pS"], st["pM"]
rng = np.random.default_rng(75)

# ---------------- (I) intervention
cand = np.ones((n, 10), bool); cand[:, 8:] = False
cand[ar, pM] = False; cand[ar, pS] = False
p = (rng.random((n, 10)) * cand).argmax(1)
a = 9 - p
ds = np.array([0.01, 0.03, 0.05, 0.1, 0.2, 0.3])
Dt, Dr = np.empty((len(ds), n)), np.empty((len(ds), n))
for k, d in enumerate(ds):
    xk = x.copy(); xk[ar, p] = S - d * M
    h = run(xk)[:, 9]
    Dt[k], Dr[k], _ = pieces(h, p, pS)
Dt /= M; Dr /= M
print(f"(I) intervention on {n} quiet final states: one old input set to S - d M")
print("    per-state slope of D_tape/M against (x - S)/M, logits per unit: quantiles 5 25 50 75 95 %")
for i, j in ((0, 2), (2, 3), (3, 4), (4, 5)):
    sl = -(Dt[j] - Dt[i]) / (ds[j] - ds[i]); slr = -(Dr[j] - Dr[i]) / (ds[j] - ds[i])
    print(f"      d from {ds[i]:.2f} to {ds[j]:.2f}: tape piece {qs(sl)}   mean {sl.mean():6.1f}  |  rest piece {qs(slr)}   mean {slr.mean():6.1f}")
print("    the same for d from 0.01 to 0.05, by the age of the entry:")
for aa in range(2, 10):
    m = a == aa
    sl = -(Dt[2] - Dt[0])[m] / 0.04; slr = -(Dr[2] - Dr[0])[m] / 0.04
    print(f"      age {aa}: tape piece {qs(sl)}   mean {sl.mean():6.1f}  |  rest piece {qs(slr)}   mean {slr.mean():6.1f}")
b = 72.0
print("    'offset' = D_tape/M + 72 d.  If it did not depend on the entry's own input it would be the same at every d.")
off = Dt + b * ds[:, None]
print(f"      sd over states of the offset at d = 0.01: {off[0].std():.2f} M")
for k in range(1, len(ds)):
    dd = off[k] - off[0]
    print(f"      offset(d = {ds[k]:.2f}) - offset(d = 0.01): mean {dd.mean():+6.2f} M, sd {dd.std():5.2f} M  (as an error in the input: sd {dd.std() / b:.3f} M)")
cell = a * 100 + st["aM"] * 10 + st["aS"]
extra = [x[:, 9] / M, x[:, 8] / M]
corr_report("offsets at d = 0.01 (entry 0.01 M below the runner-up): tape D_tape/M + 72 d, rest D_rest/M", off[0], Dr[0], cell, S / M, extra)

# ---------------- (II) natural near ties
m = (st["aT"] >= 2) & (st["T"] > S - 0.1 * M)
h = run(x[m])[:, 9]
s2 = sub(st, m)
Dt2, Dr2, Df2 = (v / s2["M"] for v in pieces(h, s2["pT"], s2["pS"]))
g = (s2["T"] - s2["S"]) / s2["M"]
cell2 = s2["aT"] * 100 + s2["aM"] * 10 + s2["aS"]
print(f"\n(II) natural states: old third within 0.1 M of the runner-up, {m.sum()} quiet final states")
for lab, D in (("tape piece", Dt2), ("rest piece", Dr2), ("full score", Df2)):
    bp = np.polyfit(g, D, 1)
    gc, Dc = resid(g, cell2), resid(D, cell2)
    bc = (gc * Dc).sum() / (gc ** 2).sum()
    print(f"   {lab}: pooled slope {bp[0]:6.1f}, R2 {np.corrcoef(g, D)[0, 1] ** 2:.3f};  slope with one offset per arrangement {bc:6.1f},"
          f" residual sd {np.std(Dc - bc * gc):5.2f} M = {np.std(Dc - bc * gc) / 72:.3f} M as an input error")
ot, orr = Dt2 - 72 * g, Dr2 - (-1) * g
corr_report("offsets: tape D_tape/M - 72 (T - S)/M, rest D_rest/M + (T - S)/M", ot, orr, cell2, s2["S"] / s2["M"], [x[m][:, 9] / s2["M"], x[m][:, 8] / s2["M"]])
ncell = np.unique(cell2).size
print(f"   ({ncell} arrangements of the three ages occur)")
