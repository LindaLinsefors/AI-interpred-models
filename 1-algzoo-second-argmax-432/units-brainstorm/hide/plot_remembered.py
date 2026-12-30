"""Figure for units.md: remembered values on one real forward pass (the worked sequence of the reports).

Cell (row t, column p) = the smallest next input that would outscore x_p after x_0..x_t have been read (bisection on the real
network, below neuron 4's threshold).  Right column = the same number for the maximum if a larger input (1.3 x maximum) came
first, i.e. with its hidden lead released.  Output: ../remembered_values.png, and the numbers in remembered_values.txt
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                   # noqa: E402
from matplotlib.patches import Rectangle                                # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                              # noqa: E402

X = [0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4]; T0, T1 = 2, 8
Us = U[::-1]
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK, SOFT, ORANGE = "#1f1f1f", "#5c5c5c", "#c2570c"
step = lambda h, x: np.maximum(x * w + W @ h, 0)
lum = lambda c: np.dot([u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4 for u in c[:3]], [0.2126, 0.7152, 0.0722])  # below 0.18 white text has the higher contrast
num = lambda v: f"{v:.2f}".replace("-", "\u2212")
inp = lambda v: f"{v:.1f}".replace("-", "\u2212")


def remembered(h, a):
    """smallest next input that outscores the input that will then be a steps old"""
    lo, hi = -2.0, -(W[4] @ h) / w[4] - 1e-9
    f = lambda x: (Us[0] - Us[a]) @ step(h, x)
    assert f(lo) < 0 <= f(hi)
    for _ in range(50):
        m = (lo + hi) / 2; lo, hi = (lo, m) if f(m) >= 0 else (m, hi)
    return hi


rows, h = [], np.zeros(16)
for t, x in enumerate(X):
    h = step(h, x); od = np.argsort(X[:t + 1])[::-1]
    if T0 <= t <= T1:
        kind = "new maximum" if od[0] == t else "new runner-up" if od[1] == t else "below the floor"
        now = t - int((Us @ h)[:t + 1].argmax())                        # the network's running answer: position of its top score
        rows.append((t, kind, od[0], [remembered(h, t + 1 - p) for p in range(t + 1)], remembered(step(h, 1.3 * X[od[0]]), t + 2 - od[0])))
        assert int(np.argmax(rows[-1][3])) == now == od[1], (t, now)       # largest in the row = running answer = true runner-up
answer = int((U @ h).argmax())

fig, ax = plt.subplots(figsize=(10.2, 5.3), dpi=170)
cmap = LinearSegmentedColormap.from_list("b", BLUES); nr, nc = len(rows), T1 + 1
for i, (t, kind, m, r, rel) in enumerate(rows):
    y = nr - 1 - i; best = int(np.argmax(r))
    for p, v in enumerate(r):
        c = cmap(np.clip(v / 1.25, 0, 1)); dark = lum(c) < 0.18
        ax.add_patch(Rectangle((p + 0.02, y + 0.03), 0.96, 0.94, fc=c, ec="none"))
        ax.text(p + 0.5, y + 0.5, num(v), ha="center", va="center", fontsize=11, color="white" if dark else INK, weight="bold" if p == best else "normal")
    ax.add_patch(Rectangle((best + 0.05, y + 0.06), 0.90, 0.88, fc="none", ec=INK, lw=2.4))
    ax.add_patch(Rectangle((m + 0.05, y + 0.06), 0.90, 0.88, fc="none", ec=ORANGE, lw=2.2, ls=(0, (3, 1.6))))
    ax.text(-0.15, y + 0.64, f"after $x_{t}$ = {inp(X[t])}", ha="right", va="center", fontsize=11, color=INK)
    ax.text(-0.15, y + 0.30, kind, ha="right", va="center", fontsize=9.5, color=SOFT)
    ax.text(nc + 1.20, y + 0.5, num(rel), ha="center", va="center", fontsize=11, color=INK)
for p in range(nc):
    ax.text(p + 0.5, nr + 0.40, f"$x_{p}$", ha="center", fontsize=11, color=SOFT)
    ax.text(p + 0.5, nr + 0.10, inp(X[p]), ha="center", fontsize=12, color=INK, weight="bold")
ax.text(-0.15, nr + 0.10, "the input itself", ha="right", fontsize=9.5, color=SOFT)
ax.text(nc + 1.20, nr + 0.10, "the maximum, if a\nlarger input came next", ha="center", fontsize=9.5, color=ORANGE, linespacing=1.25)
ax.add_patch(Rectangle((0.05, -0.62), 0.42, 0.34, fc="none", ec=INK, lw=2.4)); ax.text(0.60, -0.45, "largest in its row: the network's answer so far", va="center", fontsize=9.5, color=INK)
ax.add_patch(Rectangle((5.25, -0.62), 0.42, 0.34, fc="none", ec=ORANGE, lw=2.2, ls=(0, (3, 1.6)))); ax.text(5.80, -0.45, "the maximum so far, remembered too low", va="center", fontsize=9.5, color=INK)
ax.set_xlim(-2.35, nc + 2.30); ax.set_ylim(-0.75, nr + 0.95); ax.axis("off")
ax.set_title("Remembered value of each input: how large the next input must be to outscore it", fontsize=12.5, color=INK, pad=6, loc="left")
fig.tight_layout(pad=0.6); fig.savefig(HERE.parent / "remembered_values.png", facecolor="white"); plt.close(fig)
txt = "\n".join([f"x = {X}; the network's final answer: x_{answer} = {X[answer]}"] + [f"after x_{t} = {X[t]:+.1f}  {kind:20s} " + " ".join(f"{v:6.3f}" for v in r) + f"   | maximum x_{m} released: {rel:.3f}" for t, kind, m, r, rel in rows])
print(txt); (HERE / "remembered_values.txt").write_text(txt + "\n", encoding="utf-8")
