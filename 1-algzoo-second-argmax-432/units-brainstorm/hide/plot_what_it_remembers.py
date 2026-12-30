"""Figure of ../what_it_remembers.md: what each old input counts as, now and after one larger input, on the worked sequence.

Bar = remembered value of an input = (its score - score of a next input 0) / 61.8 after that next input 0 has been read = the next input that would get the same score.
Dashed line with dots (top row): the ceiling, i.e. the part of it that comes from the comparators 1, 6, 7, 8; the rest (ceiling - bar) comes from the other neurons.
Top row: read directly after the inputs so far.  Bottom row: a larger input (1.3 x the maximum) is read first; its own bar is not shown.  Dash = the input's own value.
Output: ../what_it_remembers.png, numbers in what_it_remembers_figure.txt"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

X = np.array([0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4]); BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#b9b7b0", "#191919", "#666666"
step = lambda h, x: np.maximum(x * w + W @ h, 0); num = lambda v: f"{v:.1f}".replace("-", "\u2212")


def ceiling(h, n):                                                       # the comparators' part of the same numbers
    g = step(h, 0.); C = [1, 6, 7, 8]; return (U[9 - n:9][:, C] - U[9, C]) @ g[C] / 61.8


def remembered(h, n):                                                    # h after n inputs -> remembered values of all n
    s = U @ step(h, 0.); return (s[9 - n:9] - s[9]) / 61.8


plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10}); fig, ax = plt.subplots(2, 3, figsize=(10.2, 5.4), sharey=True, gridspec_kw=dict(width_ratios=[4, 6, 8], hspace=.5, wspace=.07)); log = []
for c, (t, what) in enumerate(((4, "a new maximum"), (6, "a new runner-up"), (8, "a new maximum"))):
    h = np.zeros(16)
    for x in X[:t]:
        h = step(h, x)
    m, s = np.argsort(-X[:t])[:2]; col = [ORANGE if p == m else BLUE if p == s else GREY for p in range(t)]
    for r, v in enumerate((remembered(h, t), remembered(step(h, 1.3 * X[:t].max()), t + 1)[:t])):
        a = ax[r, c]; a.bar(range(t), np.maximum(v, 0), width=.62, color=col, zorder=2); log.append(f"after x_{t - 1} = {X[t - 1]:+.1f}, {'now' if r == 0 else 'after one larger input'}: " + " ".join(f"{z:.2f}" for z in v))
        for p in range(t):
            if X[p] > 0:
                a.plot([p - .42, p + .42], [X[p]] * 2, color=INK, lw=1.6, solid_capstyle="butt", zorder=3)
        if r == 0:
            q = ceiling(h, t); a.plot(range(t), q, color=SOFT, lw=1.2, ls=(0, (4, 3)), marker="o", ms=5, mfc="white", mec=SOFT, mew=1.3, zorder=4); log.append("    ceiling: " + " ".join(f"{z:.2f}" for z in q))
        k = int(v.argmax()); a.annotate("named", (k, 0), xytext=(0, -34), textcoords="offset points", ha="center", va="top", color=INK, fontsize=10, fontweight="bold")
        a.set_xticks(range(t), [f"$x_{p}$\n{num(X[p])}" for p in range(t)]); a.set_xlim(-.6, t - .4); a.set_ylim(0, 1.95); a.tick_params(length=0, colors=INK, labelsize=9.5); a.set_yticks([0, .5, 1, 1.5]); a.grid(axis="y", color="#e6e4de", lw=.8, zorder=0); a.set_axisbelow(True)
        for e in ("top", "right", "left"):
            a.spines[e].set_visible(False)
        a.spines["bottom"].set_color("#b9b7b0")
        if r == 0:
            a.set_title(f"after $x_{t - 1}$ = {num(X[t - 1])}, {what}", fontsize=10.5, color=INK, pad=8)
ax[0, 0].set_ylabel("remembered now", color=INK, fontsize=10.5); ax[1, 0].set_ylabel("remembered after\none larger input", color=INK, fontsize=10.5)
H = [plt.Rectangle((0, 0), 1, 1, color=z) for z in (BLUE, ORANGE, GREY)] + [plt.Line2D([], [], color=INK, lw=1.6), plt.Line2D([], [], color=SOFT, lw=1.2, ls=(0, (4, 3)), marker="o", ms=5, mfc="white", mec=SOFT)]
fig.legend(H, ["runner-up", "maximum", "other inputs", "own value (negative ones not drawn)", "ceiling (comparators)"], loc="upper center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(.5, 1.02), handlelength=1.3)
fig.savefig(HERE.parent / "what_it_remembers.png", dpi=170, bbox_inches="tight", facecolor="white"); print("\n".join(log)); (HERE / "what_it_remembers_figure.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
