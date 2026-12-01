"""Hand-written conditions for the tape piece's errors, checked on a fresh sample (seed 47) (2026-11-24).

The conditions were chosen from the tables of e45/e46 (seed 42).  r = S/M, g = (S - T)/M, positions pM, pS, pT.
Output: outputs/e47_tape_piece_error_verify.txt
"""
from tape_common import *

x = sample(1_000_000, 47)
h = run(x)[:, 9]
st = prefix_stats(x, 9)
q = st["quiet"]
x, h = x[q], h[q]
M, S, T3, pM, pS, pT = (st[k][q] for k in ("M", "S", "T3", "pM", "pS", "pT"))
a_tape, a_full = tape_scores(h).argmax(1), (h @ U.T).argmax(1)
wrong, wrong_full = a_tape != pS, a_full != pS
r, g = S / M, (S - T3) / M

L = [f"{len(x)} quiet final states (seed 47). tape piece wrong: {wrong.mean():.4f}",
     f"when wrong, the named input is older than the runner-up: tape piece {np.mean(a_tape[wrong] < pS[wrong]):.3f}, "
     f"full network {np.mean(a_full[wrong_full] < pS[wrong_full]):.3f}",
     f"when wrong, the named input is x0: tape piece {np.mean(a_tape[wrong] == 0):.3f}, x0 or x1: {np.mean(a_tape[wrong] <= 1):.3f}"]
conds = [
    ("1 S at x7, M at x0 or x1", (pS == 7) & (pM <= 1)),
    ("2 S at x7, T at x0..x2, g < 0.16", (pS == 7) & (pT <= 2) & (g < 0.16)),
    ("3 T older than S, g < 0.05", (pT < pS) & (g < 0.05)),
    ("4 M older than S, r > 0.98", (pM < pS) & (r > 0.98)),
    ("5 r < 0.2", r < 0.2),
]
L.append(f"\n{'condition':<36}{'share of states':>16}{'tape piece wrong':>18}{'share of errors':>17}")
flag = np.zeros(len(x), bool)
for name, c in conds:
    L.append(f"{name:<36}{c.mean():16.3f}{wrong[c].mean():18.3f}{c[wrong].mean():17.3f}")
    flag |= c
rest7 = ~flag & (pS == 7)
other = ~flag & (pS < 7)
for name, c in (("any of 1-5", flag), ("none, S at x7", rest7), ("none, S older", other)):
    L.append(f"{name:<36}{c.mean():16.3f}{wrong[c].mean():18.3f}{c[wrong].mean():17.3f}")
L.append(f"\nrule 'wrong iff any of 1-5': correct in {np.mean(flag == wrong):.3f} of states (always 'right': {1 - wrong.mean():.3f})")

out = "\n".join(L)
print(out)
(HIDE / "outputs" / "e47_tape_piece_error_verify.txt").write_text(out + "\n", encoding="utf-8")
