"""s7: two follow-ups.
 (a) S_pos transplant in final states that are NOT quiet because the maximum is new (a_M = 0 or 1), split by a_M.
     In all of these the runner-up is the maximum that was just overtaken.
 (b) per-state slope of the FULL score difference s[p] - s[p_S] against the entry's own input (intervention of s4),
     to see whether the scatter of the slope belongs to the tape piece or to the network's comparison itself."""
from sc import *

x0 = sample(700_000, 79)
s0 = stats(x0, 9)
rng = np.random.default_rng(80)
print("(a) S_pos pairs (runner-up swapped with another old position), hybrid = rest of A + tape of B")
for lab, mask in (("a_M = 0, a_S >= 2, S > 0", (s0["aM"] == 0) & (s0["aS"] >= 2) & (s0["S"] > 0)),
                  ("a_M = 1, a_S >= 2, S > 0", (s0["aM"] == 1) & (s0["aS"] >= 2) & (s0["S"] > 0)),
                  ("quiet, a_M = 2", s0["quiet"] & (s0["aM"] == 2)), ("quiet, a_M >= 3", s0["quiet"] & (s0["aM"] >= 3)),
                  ("quiet, a_S = 2 (donor's runner-up older)", s0["quiet"] & (s0["aS"] == 2))):
    x, st = x0[mask], sub(s0, mask)
    n = len(x); ar = np.arange(n)
    cand = np.ones((n, 10), bool); cand[:, 8:] = False
    cand[ar, st["pM"]] = False; cand[ar, st["pS"]] = False
    j = (rng.random((n, 10)) * cand).argmax(1)
    xB = x.copy(); xB[ar, j], xB[ar, st["pS"]] = x[ar, st["pS"]], x[ar, j]
    hA, hB = run(x)[:, 9], run(xB)[:, 9]
    aH = ans(hybrid(hA, hB)); aR = ans(hybrid(hB, hA))
    print(f"   {lab:42s} n = {n:6d}  intact right {np.mean(ans(hA) == st['pS']):.3f}   hybrid names donor's runner-up {np.mean(aH == j):.3f},"
          f" recipient's {np.mean(aH == st['pS']):.3f}, the maximum {np.mean(aH == st['pM']):.3f}"
          f"   |  reverse (rest of B + tape of A) names A's runner-up {np.mean(aR == st['pS']):.3f}")

print("\n(b) intervention: one old input set to S - d M in quiet final states; per-state slope between d = 0.01 and d = 0.05")
m = s0["quiet"]
x, st = x0[m][:250_000], sub(s0, m)
st = {k: v[:250_000] for k, v in st.items()}
n = len(x); ar = np.arange(n)
cand = np.ones((n, 10), bool); cand[:, 8:] = False
cand[ar, st["pM"]] = False; cand[ar, st["pS"]] = False
p = (rng.random((n, 10)) * cand).argmax(1)
D = {}
for d in (0.01, 0.05):
    xk = x.copy(); xk[ar, p] = st["S"] - d * st["M"]
    h = run(xk)[:, 9]
    s, stp = h @ U.T, tape_scores(h)
    D[d] = ((s[ar, p] - s[ar, st["pS"]]) / st["M"], (stp[ar, p] - stp[ar, st["pS"]]) / st["M"])
sf = -(D[0.05][0] - D[0.01][0]) / 0.04
stp_ = -(D[0.05][1] - D[0.01][1]) / 0.04
fmt = lambda v: "  ".join(f"{q:6.1f}" for q in np.quantile(v, [.05, .25, .5, .75, .95]))
print(f"   full score: quantiles 5 25 50 75 95 %: {fmt(sf)}   mean {sf.mean():.1f}")
print(f"   tape piece: quantiles 5 25 50 75 95 %: {fmt(stp_)}   mean {stp_.mean():.1f}")
print(f"   share of states with the tape slope within 72 +- 15: {np.mean(np.abs(stp_ - 72) < 15):.3f};  full score within 74 +- 15: {np.mean(np.abs(sf - 74) < 15):.3f}")
print(f"   correlation of the two per-state slopes: {np.corrcoef(sf, stp_)[0, 1]:.3f}")
third = p == st["pT"]
print(f"   entry was the third before the move (share {third.mean():.3f}): tape slope quantiles {fmt(stp_[third])};  otherwise {fmt(stp_[~third])}")
