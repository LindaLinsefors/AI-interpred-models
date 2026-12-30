"""Runner, 2026-12-30 (units brainstorm). The register: the modes runner, short clock, h2, h3, alternating re-cut into slots.

Count: 13 non-pulse dimensions = echo (1) + transient (1) + level (1) + clock (2) + these five modes (1 + 2 + 2 + 2 + 1 = 8).
A sequence has ten inputs: age 0 is read from the echo, age 1 from neuron 5, and ages 2..9 are eight ages.
Idea: the eight dimensions are one slot per age 2..9.

Slot basis: b_j = A^j P_R W[N, 5], j = 0..7, P_R = projection on the five modes along the others.  Neuron 5's pulse for an
input enters N when that input is 2 steps old, so slot j belongs to the input of age j + 2, and A b_j = b_(j+1) exactly:
between events the register only shifts.  Slot content m[a] (a = 2..9) = coefficient of b_(a-2) = "how many units of
neuron 5's mark the input of age a carries".

 (1) what one unit of each slot puts on the scores (should be one bump per slot)
 (2) what each source writes, in slots + level, clock, transient, echo
 (3) who reads the slots: thresholds and pulse neurons
Output: runner_slots3.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                                    # noqa: E402
from modes import IS_COMPLEX, LAM, LEFT, NAMES, RIGHT              # noqa: E402

o = np.array(ORD); A = W[np.ix_(o, o)]
REG = [k for k in NAMES if k in ("runner", "short", "h2", "h3", "alt")]
P_R = sum((2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k])) for k in REG)
b = [P_R @ W[o, 5]]
for _ in range(7):
    b.append(A @ b[-1])
B = np.stack(b, 1)                                                  # 13 x 8
SLOT = np.linalg.pinv(B) @ P_R                                      # 8 x 13: slot contents m[2..9] of a state
Z = np.stack([LEFT["level"].real, LEFT["clock"].real, LEFT["clock"].imag, LEFT["trans"].real, LEFT["echo"].real])
if __name__ == "__main__":
    out = [f"register modes: {REG}; condition number of the slot basis {np.linalg.cond(B):.1f}; "
           f"|P_R - B SLOT| = {np.abs(P_R - B @ SLOT).max():.1e}", ""]
    out.append("(1) score of the entry of age a (columns) per unit of slot content (rows: slot = age of the marked input); "
               "read at the same step")
    out.append("    slot | " + " ".join(f"a={a:<4d}" for a in range(10)))
    for j in range(8):
        out.append(f"      {j + 2:2d} | " + " ".join(f"{x:+6.2f}" for x in U[::-1][:, o] @ B[:, j]))
    out += ["", "(2) what each source writes.  Slots = age of the input that marks are on, at the step the pattern enters the 13 neurons",
            "    source (unit)                          | " + " ".join(f"m[{a}]  " for a in range(2, 10)) + "| level  clock Re  Im   trans  echo"]

    def row(name, pat):
        s, z = SLOT @ pat, Z @ pat
        out.append(f"    {name:39s}| " + " ".join(f"{x:+6.2f}" for x in s) + " | " + " ".join(f"{x:+6.2f}" for x in z))

    row("n5, 1 unit (its input is 2 old)", W[o, 5])
    row("n4, x - theta_4 = 1 (its input is 1 old)", W[o, 4] * w[4])
    row("n4, one step later (its input is 2 old)", A @ W[o, 4] * w[4])
    row("n9, 1 unit (the new maximum is 2 old)", W[o, 9])
    row("input x = 1 (0 old)", w[o])
    row("input x = 1, two steps later (2 old)", A @ A @ w[o])
    for n in (1, 6, 7, 8):
        row(f"comparator {n} off, x - theta_{n} = 1", (o == n) * abs(w[n]))
    for n in (0, 2, 3, 10, 11, 12, 13, 14, 15):
        row(f"neuron {n} clipped by 1", (o == n) * 1.0)
    out += ["", "(3) who reads the register: threshold (comparators, neuron 4) or pre-activation (neurons 5, 9) per unit of slot content,",
            "    and per unit of level, clock Re, Im, trans, echo coordinate"]
    Rcoef = {"slots": B, "rest": np.stack([RIGHT["level"].real, 2 * RIGHT["clock"].real, -2 * RIGHT["clock"].imag,
                                          RIGHT["trans"].real, RIGHT["echo"].real], 1)}
    for n, sc, lab in [(1, 1 / abs(w[1]), "theta_1"), (6, 1 / abs(w[6]), "theta_6"), (7, 1 / abs(w[7]), "theta_7"),
                       (8, 1 / abs(w[8]), "theta_8"), (4, -1 / w[4], "theta_4"), (5, 1.0, "pre 5"), (9, 1.0, "pre 9")]:
        s, z = W[n, o] @ Rcoef["slots"] * sc, W[n, o] @ Rcoef["rest"] * sc
        out.append(f"    {lab:39s}| " + " ".join(f"{x:+6.3f}" for x in s) + " | " + " ".join(f"{x:+6.3f}" for x in z))
    txt = "\n".join(out)
    print(txt)
    (HERE / "runner_slots3.txt").write_text(txt + "\n", encoding="utf-8")
