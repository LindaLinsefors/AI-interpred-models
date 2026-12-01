"""Which part of the rest piece repairs the tape piece's errors? (2026-11-24)

The rest piece is a sum of six terms: the modes level, runner, clock, trans, echo and the pulse neurons 4, 5, 9.
For every subset of them added to the tape piece: error rate on quiet final states, by position of the runner-up.
Also the mean entries of the tape piece and of each term, for the runner-up at x7.
Output: outputs/e43_tape_piece_error_sources.txt
"""
from itertools import combinations

from e42_tape_piece_errors import *

Uo = U[:, ORD]
piece = {n: h[:, ORD] @ projector([n]).T @ Uo.T for n in REST}          # score piece of each rest mode
piece["pulse"] = h[:, PULSE] @ U[:, PULSE].T
names = list(piece)
assert np.abs(tape + sum(piece.values()) - full).max() < 1e-6

L = []
P = lambda s="": L.append(s)
groups = [("all", np.ones(len(x), bool)), ("pS=7", pS == 7), ("pS=6", pS == 6), ("pS=5", pS == 5), ("pS<=4", pS <= 4)]
P("error rate when the answer is read from the tape piece plus the listed terms of the rest piece")
P(f"{'added':<34}" + "".join(f"{g:>8}" for g, _ in groups))
rows = []
for k in range(len(names) + 1):
    for sub in combinations(names, k):
        s = tape + sum(piece[n] for n in sub)
        err = s.argmax(1) != pS
        rows.append((err.mean(), " + ".join(sub) or "(nothing)", [err[g].mean() for _, g in groups]))
for k in (0, 1, 2, 3, 6):                                                # all subsets of these sizes
    for e, nm, by in sorted(r for r in rows if len(r[1].split(" + ")) == k or (k == 0 and r[1] == "(nothing)")):
        if (k == 0) == (nm == "(nothing)"):
            P(f"{nm:<34}" + "".join(f"{v:8.3f}" for v in by))
    P()

P("mean entries / M for the runner-up at x7 (columns x0..x9), states with the maximum at x3, x4 or x5")
k = (pS == 7) & np.isin(pM, [3, 4, 5])
for nm, s in [("tape", tape), *piece.items(), ("full", full)]:
    P(f"{nm:<8}" + " ".join(f"{v:7.2f}" for v in (s[k] / M[k, None]).mean(0)))
P("the same, entry minus the runner-up's entry (x7), median over states; entries of non-top-three inputs only")
low = (np.arange(10)[None] != pM[:, None]) & (np.arange(10)[None] != pT[:, None])
for nm, s in [("tape", tape), ("tape+trans+echo", tape + piece["trans"] + piece["echo"]), ("full", full)]:
    d = np.where(low[k], (s[k] - s[k][:, [7]]) / M[k, None], np.nan)
    P(f"{nm:<16}" + " ".join(f"{v:7.2f}" for v in np.nanmedian(d, 0)))

out = "\n".join(L)
print(out)
(HIDE / "outputs" / "e43_tape_piece_error_sources.txt").write_text(out + "\n", encoding="utf-8")
