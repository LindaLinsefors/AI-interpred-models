"""Random quiet final states: inputs, full scores and tape piece of the scores against the index (2026-11-24).

One panel per state. Inputs on the left axis, scores on the right axis. Output: ../tape_piece_samples.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tape_common import *

ROWS, COLS = 3, 4
x = sample(2000, 49)
st = prefix_stats(x, 9)
x, pS = x[st["quiet"]][: ROWS * COLS], st["pS"][st["quiet"]][: ROWS * COLS]
h = run(x)[:, 9]
full, tape = h @ U.T, tape_scores(h)
C_IN, C_FULL, C_TAPE = "#444444", "#1f77b4", "#d95f02"
idx = np.arange(10)

fig, axes = plt.subplots(ROWS, COLS, figsize=(4.6 * COLS, 3.3 * ROWS))
for i, ax in enumerate(axes.flat):
    ax2 = ax.twinx()
    ax.axvline(pS[i], color="0.85", lw=6, zorder=0)
    l1, = ax.plot(idx, x[i], "o-", color=C_IN, lw=1.5, ms=4)
    l2, = ax2.plot(idx, full[i], "s-", color=C_FULL, lw=1.5, ms=4)
    l3, = ax2.plot(idx, tape[i], "^-", color=C_TAPE, lw=1.5, ms=4)
    ok = lambda s: "right" if s[i].argmax() == pS[i] else f"wrong ($x_{s[i].argmax()}$)"
    ax.set_title(f"runner-up $x_{pS[i]}$;  full: {ok(full)},  tape: {ok(tape)}", fontsize=9)
    ax.set_xticks(idx)
    ax.set_xlabel("index of the input")
    ax.set_ylabel("input value", color=C_IN)
    ax2.set_ylabel("score", color=C_FULL)
    ax.axhline(0, color="0.8", lw=0.6, zorder=0)
fig.legend([l1, l2, l3], ["input $x$ (left axis)", "full score $U h_9$ (right axis)", "tape piece of the score (right axis)"],
           loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=False, fontsize=11)
fig.suptitle("Random quiet final states (grey bar: the true runner-up)", y=0.995, fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "tape_piece_samples.png", dpi=130)
