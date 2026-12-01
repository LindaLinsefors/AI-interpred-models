"""Accuracy on quiet final states when the answer is read from one piece of the scores only (2026-11-24).

    s = U h_9 = s_tape + s_rest,   s_tape = U (tape part of h_9),   answer = argmax of the piece.
Quiet final state: a_M >= 2, a_S >= 2, S_9 > 0 (tape_common.prefix_stats).  The true answer is then an old entry
(age >= 2, entries 0..7), so the argmax is taken twice: over all ten entries, and over the eight old entries.
Output: outputs/e41_tape_piece_accuracy.txt
"""
from tape_common import *

N_SEQ = 1_000_000
lines = []
for dist in ("normal", "uniform"):
    x = sample(N_SEQ, 41, dist)
    h = run(x)[:, 9]
    st = prefix_stats(x, 9)
    q, pS, pM = st["quiet"], st["pS"], st["pM"]
    full, tape = h @ U.T, tape_scores(h)
    lines.append(f"\n{dist} inputs, {N_SEQ} sequences, quiet final states: {q.mean():.3f} ({q.sum()})")
    lines.append(f"{'piece':<12}{'all 10 entries':>16}{'old entries only':>18}")
    for name, s in (("full score", full), ("tape piece", tape), ("rest piece", full - tape)):
        acc = [np.mean(s[q][:, :k].argmax(1) == pS[q]) for k in (10, 8)]
        lines.append(f"{name:<12}{acc[0]:>16.4f}{acc[1]:>18.4f}")
    a = tape[q].argmax(1)                                  # where the tape piece's answer goes, all ten entries
    wrong = a != pS[q]
    lines.append(f"tape piece, all 10 entries: names the maximum {np.mean(a == pM[q]):.4f}, the newest input (age 0) "
                 f"{np.mean(a == 9):.4f}, age 1 {np.mean(a == 8):.4f}, another old input "
                 f"{np.mean(wrong & (a < 8) & (a != pM[q])):.4f}")

out = "\n".join(lines)
print(out)
(HIDE / "outputs" / "e41_tape_piece_accuracy.txt").write_text(out + "\n", encoding="utf-8")
