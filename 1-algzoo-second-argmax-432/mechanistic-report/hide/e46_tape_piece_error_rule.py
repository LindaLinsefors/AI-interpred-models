"""A small readable rule for the tape piece's errors, and the score profile of one write (2026-11-24).

1. Decision trees with few leaves on the top three inputs: positions pM, pS, pT, r = S/M, g = (S - T)/M and the two
   flags "maximum older than runner-up", "third older than runner-up".  Fitted on 300,000 states, tested on the others.
2. What a pulse of neuron 5 puts into the scores, j steps after it is written (the input that caused it then has age
   2 + j, entry 7 - j at the last step): tape share, trans + echo share, all nine modes.
Output: outputs/e46_tape_piece_error_rule.txt
"""
from sklearn.tree import DecisionTreeClassifier, export_text

from e42_tape_piece_errors import *

L = []
P = lambda s="": L.append(s)
F = np.c_[pM, pS, pT, S / M, (S - T3) / M, pM < pS, pT < pS]
fn = ["pM", "pS", "pT", "r", "g", "M_older", "T_older"]
n_fit = 300_000
tr, te = slice(0, n_fit), slice(n_fit, None)
P(f"decision trees; tape piece wrong in {wrong[te].mean():.4f} of the test states")
P(f"{'leaves':>7}{'correct':>9}{'flagged':>9}{'precision':>11}{'recall':>8}")
for leaves in (4, 8, 12, 16, 24, 48, 200):
    tree = DecisionTreeClassifier(max_leaf_nodes=leaves, random_state=0).fit(F[tr], wrong[tr])
    f = tree.predict(F[te])
    P(f"{leaves:>7}{np.mean(f == wrong[te]):9.3f}{f.mean():9.3f}{wrong[te][f].mean():11.3f}{f[wrong[te]].mean():8.3f}")
    if leaves == 12:
        keep = export_text(tree, feature_names=fn, show_weights=False)
P("\nthe tree with 12 leaves (class True = tape piece wrong)")
P(keep)

P("score profile of a unit pulse of neuron 5, entries x0..x9, j steps after it is written (resting map, no gate changes)")
A, Uo, k5 = W[np.ix_(ORD, ORD)], U[:, ORD], W[ORD, 5]
P_fast = projector(["trans", "echo"])
for j in range(4):
    v = np.linalg.matrix_power(A, j) @ k5
    P(f"j={j} (entry x{7 - j})")
    for nm, Pm in (("tape", P_TAPE), ("trans+echo", P_fast), ("all modes", np.eye(13))):
        P(f"   {nm:<11}" + " ".join(f"{u:7.2f}" for u in Uo @ Pm @ v))

out = "\n".join(L)
print(out)
(HIDE / "outputs" / "e46_tape_piece_error_rule.txt").write_text(out + "\n", encoding="utf-8")
