"""The tape piece's errors on quiet final states, split by what it names instead of the runner-up (2026-11-24).

Types: names the maximum / the third / an input outside the top three.
Output: outputs/e45_tape_piece_error_types.txt
"""
from e42_tape_piece_errors import *

gap, r = (S - T3) / M, S / M
typ = np.where(~wrong, 0, np.where(rank == 1, 1, np.where(rank == 3, 2, 3)))
tn = ["right", "maximum", "third", "outside top 3"]
L = []
P = lambda s="": L.append(s)
qs = lambda v: "  ".join(f"{u:5.2f}" for u in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]))

P("type            share of states   quantiles 10/25/50/75/90 of (S-T)/M            of S/M")
for k in range(4):
    b = typ == k
    P(f"{tn[k]:<16}{b.mean():8.4f}          {qs(gap[b])}      {qs(r[b])}")

P("\nrate of each error type by position of the runner-up (columns x0..x7)")
for k in (1, 2, 3):
    P(f"{tn[k]:<16}" + " ".join(f"{np.mean(typ[pS == s] == k):6.3f}" for s in range(8)))

P("\n--- names the maximum: rate by S/M (rows) and distance pM - pS (columns -7..7)")
ed = [0, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0001]
D = pM - pS
P("S/M        " + " ".join(f"{d:>6}" for d in range(-7, 8) if d))
for lo, hi in zip(ed[:-1], ed[1:]):
    b = (r >= lo) & (r < hi)
    P(f"{lo:4.2f}-{hi:4.2f}  " + " ".join(f"{np.mean(typ[b & (D == d)] == 1):6.3f}" for d in range(-7, 8) if d))

P("\n--- names the third: rate by (S-T)/M (rows) and distance pT - pS (columns -7..9)")
ed = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 10]
D = pT - pS
P("(S-T)/M    " + " ".join(f"{d:>6}" for d in range(-7, 10) if d))
for lo, hi in zip(ed[:-1], ed[1:]):
    b = (gap >= lo) & (gap < hi)
    P(f"{lo:4.2f}-{hi:5.2f} " + " ".join(f"{np.mean(typ[b & (D == d)] == 2):6.3f}" if (b & (D == d)).sum() > 200 else "     ." for d in range(-7, 10) if d))
P("the same for the full network")
tf = (a_full == pT)
for lo, hi in zip(ed[:-1], ed[1:]):
    b = (gap >= lo) & (gap < hi)
    P(f"{lo:4.2f}-{hi:5.2f} " + " ".join(f"{np.mean(tf[b & (D == d)]):6.3f}" if (b & (D == d)).sum() > 200 else "     ." for d in range(-7, 10) if d))

P("\n--- names an input outside the top three: rate by position of the maximum (rows) and of the runner-up (columns)")
for m in range(8):
    P(f"pM={m} " + " ".join(f"{np.mean(typ[(pM == m) & (pS == s)] == 3):6.3f}" if m != s else "     -" for s in range(8)))
b = typ == 3
P("named position (x0..x7): " + " ".join(f"{np.mean(a_tape[b] == p):6.3f}" for p in range(8)))
xn = x[ar, a_tape]
P(f"value of the named input / M, quantiles: {qs((xn / M)[b])};  it is negative in {np.mean(xn[b] < 0):.3f}")
P("rate by S/M, for the runner-up at x7 and older:")
ed = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0001]
for lo, hi in zip(ed[:-1], ed[1:]):
    c = (r >= lo) & (r < hi)
    P(f"  {lo:4.2f}-{hi:4.2f}:  pS=7 {np.mean(typ[c & (pS == 7)] == 3):.3f}   pS<7 {np.mean(typ[c & (pS < 7)] == 3):.3f}")
P("runner-up at x7: rate by x9/M (rows) and x8/M (columns)")
ed = [-10, -1, -0.5, 0, 0.3, 0.6, 1]
P("x9/M \\ x8/M  " + " ".join(f"{lo:>5.1f}.." for lo in ed[:-1]))
for lo, hi in zip(ed[:-1], ed[1:]):
    c = (pS == 7) & (xs9 := x[:, 9] / M >= lo) & (x[:, 9] / M < hi)
    P(f"  {lo:5.1f}..     " + " ".join(f"{np.mean(typ[c & (x[:, 8] / M >= l2) & (x[:, 8] / M < h2)] == 3):7.3f}" for l2, h2 in zip(ed[:-1], ed[1:])))

out = "\n".join(L)
print(out)
(HIDE / "outputs" / "e45_tape_piece_error_types.txt").write_text(out + "\n", encoding="utf-8")
