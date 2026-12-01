"""Is the tape piece biased towards entry x0, and which term of the rest piece is the counterweight? (2026-11-24)

1. Bias of each piece: its entry at x0 minus the mean of its entries at x1..x7, in units of M, averaged over the
   quiet final states in which x0 and the compared entries are outside the top three.
2. Error rate when a term of the rest piece is added to the tape piece at entry x0 only, or at all entries.
Output: outputs/e48_tape_piece_x0_bias.txt
"""
from e42_tape_piece_errors import *

Uo = U[:, ORD]
piece = {n: h[:, ORD] @ projector([n]).T @ Uo.T for n in REST}
piece["pulse"] = h[:, PULSE] @ U[:, PULSE].T
rest = full - tape
groups = [("all", np.ones(len(x), bool)), ("pS=7", pS == 7), ("pS=6", pS == 6), ("pS=5", pS == 5), ("pS<=4", pS <= 4)]
low = np.ones((len(x), 8), bool)                                   # old entries outside the top three
for p in (pM, pS, pT):
    low[ar[p < 8], p[p < 8]] = False
L = []
P = lambda s="": L.append(s)

P("1. entry x0 minus mean of the entries x1..x7, / M (entries of inputs outside the top three only)")
P(f"{'piece':<10}" + "".join(f"{g:>8}" for g, _ in groups))
for nm, s in [("tape", tape), *piece.items(), ("rest", rest), ("full", full)]:
    d = s[:, 0] - np.nanmean(np.where(low[:, 1:], s[:, 1:8], np.nan), 1)
    P(f"{nm:<10}" + "".join(f"{np.nanmean((d / M)[g & low[:, 0]]):8.2f}" for _, g in groups))

P("\nreadout vector of the transient mode, U r_trans, entries x0..x9 (largest entry scaled to -1):")
v = (Uo @ RIGHT["trans"]).real
P("   " + " ".join(f"{u:6.2f}" for u in -v / np.abs(v).max() * np.sign(v[0])))

P("\n2. error rate of the tape piece with a term of the rest piece added")
P(f"{'added':<26}" + "".join(f"{g:>8}" for g, _ in groups))
def row(nm, s):
    err = s.argmax(1) != pS
    P(f"{nm:<26}" + "".join(f"{err[g].mean():8.3f}" for _, g in groups))
row("(nothing)", tape)
for nm, s in [*piece.items(), ("whole rest piece", rest)]:
    only0 = tape.copy(); only0[:, 0] += s[:, 0]
    row(f"{nm}, at x0 only", only0)
    row(f"{nm}, at all entries", tape + s)
skip0 = tape.copy(); skip0[:, 0] = -np.inf
err = skip0.argmax(1) != pS
P(f"{'x0 left out of the argmax':<26}" + "".join(f"{err[g & (pS != 0)].mean():8.3f}" for _, g in groups) + "   (states with pS != 0)")

out = "\n".join(L)
print(out)
(HIDE / "outputs" / "e48_tape_piece_x0_bias.txt").write_text(out + "\n", encoding="utf-8")
