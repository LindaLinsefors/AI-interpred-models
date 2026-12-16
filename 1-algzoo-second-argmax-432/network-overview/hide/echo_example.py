"""Juniper, 2026-12-16, for Linda's question: actual steps in which the input switches comparators off.
What is the input's pattern w x_t, what does it effectively change once the ReLU has acted, and how do the two split
over the modes?  Figure ../echo_example.png: six examples, one pair of panels each, below each other (she asked for the
vectors written out with colour coding, then for five more examples in the same form).

On the 13 non-pulse neurons, with  prev = W h_(t-1)  (what the previous state sends):
    incoming vector            w x_t
    effective incoming vector  ReLU(prev + w x_t) - ReLU(prev)      what the input really changes in h_t
    difference                 effective - incoming                 what the ReLU keeps the input from taking away
The right-hand panels (Linda's request, 12-16 15:07) have five columns, in mode coordinates:
    incoming, effective incoming  as above
    with input      the actual state after this step:        h_t = ReLU(prev + w x_t)
    without input   the state if this input had been 0:      ReLU(prev);  with input - without input = effective incoming
    rest            no input, no ReLU on the non-pulse neurons, and the pulse neurons of the previous state set to 0:
                    W[non-pulse, non-pulse] h_(t-1)[non-pulse], i.e. each coordinate of step t-1 times its eigenvalue
Mode basis and signs: those of plots/synthesis_matrix.png (full_account.py's ANALYSIS / SYNTHESIS, echo flipped), so
a vector's coordinate in mode k is  sum_n (right-hand plot, column k)[n] * vector[n].
Colours: the same linear scale in every panel, clipped at +-15; numbers are the values.  Coordinates of different modes are
not comparable in size (they depend on how each mode is scaled).

Outputs: ../echo_example.png, echo_example.txt.   Run: python -B echo_example.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
sys.path.insert(0, str(CASE / "hide"))
sys.path.insert(0, str(CASE.parent / "reverse-engineered-networks" / "1-algzoo-second-argmax-432" / "code"))
sys.path.insert(0, str(CASE / "mechanistic-report" / "hide"))
import full_account as fa                                          # noqa: E402
from common import W, w                                            # noqa: E402
from plot_weights import ORDER, UNIT_COLOR                         # noqa: E402
from plot_weights_modes import MODE_COLOR, MODE_NAMES, SIGN        # noqa: E402

WORKED = [0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4]    # the worked example of the reports
B = [1.0, 0.2, -0.3, 0.5, 0.1, 0.7, -0.2, 0.9, 0.6, 0.3]
C = [0.5, 1.5, -0.4, 0.2, 1.0, -0.6, 1.2, 0.3, 2.0, 0.8]
D = [0.3, 1.0, 0.4, 1.4, -0.2, 0.6, 0.1, -0.4, 0.5, 0.2]
E = [1.0, 0.6, -0.2, 0.3, 0.1, 1.3, -0.1, 0.4, 0.2, -0.3]
F = [0.2, 1.0, 0.5, -0.3, 0.7, 0.1, -0.5, 1.1, 0.3, 0.0]
# (sequence, step).  1-4: new runners-up; 5-10: new maxima (7-10 added at Linda's request, 12-16 15:13), with the old
# maximum 3, 7, 1, 2, 4, 5 and 6 steps old; in the last one the new maximum is only 0.1 above the old one
EXAMPLES = [(WORKED, 5), (B, 5), (B, 3), (B, 7), (WORKED, 3), (C, 8), (C, 1), (D, 3), (WORKED, 7), (E, 5), (F, 7)]

o = list(fa.ORDINARY)
A = fa.ANALYSIS * SIGN[:, None]; S = fa.SYNTHESIS * SIGN
rows = [o.index(n) for n in ORDER if n in o]
cols = ["incoming\nw · x_t", "effective\nincoming", "difference"]
cols_modes = ["incoming\nw · x_t", "effective\nincoming", "with\ninput", "without\ninput", "rest"]


def compute(X, T):
    h = np.zeros(16)
    for xv in X[:T + 1]:
        hp = h.copy()
        h = np.maximum(w * xv + W @ h, 0)
    x = X[T]
    prev = (W @ hp)[o]
    incoming = w[o] * x
    effective = np.maximum(prev + incoming, 0) - np.maximum(prev, 0)
    vecs = np.stack([incoming, effective, effective - incoming], 1)        # (13 neurons, 3)
    assert np.allclose(S @ (A @ vecs), vecs)
    before = sorted(X[:T])
    M, R = before[-1], (before[-2] if len(before) > 1 else None)
    e = T - int(np.argmax(X[:T]))                                    # steps since the maximum before arrived
    kind = "a new maximum" if x > M else ("a new runner-up" if R is None or x > R else "below the runner-up")
    th = {n: prev[o.index(n)] / abs(w[n]) for n in (1, 6, 7, 8)}
    off = [n for n in th if prev[o.index(n)] > 0 and x > th[n]]
    with_in, without_in = np.maximum(prev + incoming, 0), np.maximum(prev, 0)
    rest = W[np.ix_(o, o)] @ hp[o]
    modes = A @ np.stack([incoming, effective, with_in, without_in, rest], 1)   # (13 coordinates, 5)
    assert np.allclose(modes[:, 2] - modes[:, 3], modes[:, 1])
    return dict(x=x, vecs=vecs, coords=modes, kind=kind, M=M, R=R, th=th, off=off, e=e, n4=max((w * x + W @ hp)[4], 0), prev=prev)


def heat(ax, M, title, vmax, cols=cols):
    # one colour scale for all left-hand panels, another for all right-hand ones; linear, and clipped at
    # +-CLIP, so that small values get more of the colour range (Linda's choice, 12-16, after trying a square root)
    rel = np.clip(M / vmax, -1, 1)
    ax.imshow(rel, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            ax.text(c, r, f"{M[r, c]:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(rel[r, c]) > 0.6 else "black")
    ax.set_xticks(range(len(cols)), cols, fontsize=9.5); ax.xaxis.tick_top()
    ax.set_title(title, fontsize=10.5, pad=38)


out = []
DATA = [compute(X, T) for X, T in EXAMPLES]
CLIP = 15.0
VL = CLIP
VR = CLIP
fig = plt.figure(figsize=(13.5, 7.9 * len(EXAMPLES)))
subs = fig.subfigures(len(EXAMPLES), 1)
for k, ((X, T), sf) in enumerate(zip(EXAMPLES, subs)):
    d = DATA[k]
    head = (f"Example {k + 1}.  Step {T} of x = {tuple(X)}:  x_{T} = {d['x']}, {d['kind']} "
            f"(maximum before: {d['M']}, arrived {d['e']} steps earlier; runner-up before: {d['R']}).")
    line2 = ("Comparator thresholds: " + ", ".join(f"θ{n} = {v:.2f}" for n, v in d["th"].items())
             + ".\nSwitched off by the input: " + (", ".join(f"comparator {n}" for n in d["off"]) or "none")
             + (f".  Neuron 4 fires ({d['n4']:.2f})." if d["n4"] > 0 else "."))
    out += [head, line2, "  by neuron:  n   from the previous state   incoming w x_t   effective   difference"]
    for r in rows:
        out.append(f"            {o[r]:3d}       {d['prev'][r]:+8.2f}            " + "    ".join(f"{v:+8.2f}" for v in d["vecs"][r]))
    out.append("  by mode (complex modes have two coordinates): incoming | effective incoming | with input | without input | rest")
    for g, name in zip(fa.GROUPS, MODE_NAMES):
        out.append(f"     {name:14s} " + " | ".join(" ".join(f"{d['coords'][j, c]:+7.2f}" for j in g).ljust(15) for c in range(5)))
    out.append("")
    a1, a2 = sf.subplots(1, 2, width_ratios=[3, 5])
    heat(a1, d["vecs"][rows], "on the 13 non-pulse neurons", VL)
    a1.set_yticks(range(13), [str(o[r]) for r in rows])
    for tk, r in zip(a1.get_yticklabels(), rows):
        tk.set_color(UNIT_COLOR[o[r]]); tk.set_fontweight("bold")
    a1.axhline(3.5, color="k", lw=1.5)
    a1.set_ylabel("neuron  (blue: comparators)")
    heat(a2, d["coords"], "in mode coordinates", VR, cols_modes)
    a2.set_yticks([np.mean(g) for g in fa.GROUPS], MODE_NAMES)
    for tk in a2.get_yticklabels():
        tk.set_color(MODE_COLOR); tk.set_fontweight("bold")
    for g in fa.GROUPS[:-1]:
        a2.axhline(g[-1] + 0.5, color="k", lw=1.2)
    sf.text(0.5, 0.99, f"Example {k + 1}:  {d['kind']}", ha="center", va="top", fontsize=13, fontweight="bold")
    sf.text(0.5, 0.955, f"Step {T} of x = {tuple(X)}:  x_{T} = {d['x']}  (maximum before: {d['M']}, arrived {d['e']} steps earlier; runner-up before: {d['R']}).\n" + line2,
            ha="center", va="top", fontsize=10)
    sf.subplots_adjust(left=0.06, right=0.985, top=0.79, bottom=0.085, wspace=0.26)
fig.text(0.5, 0.0015, "incoming = w · x_t;   effective incoming = ReLU(prev + w · x_t) − ReLU(prev), with prev = W h_(t−1);   difference = effective − incoming.\n"
         "with input = the actual state after this step;   without input = the state if this input had been 0;   "
         "rest = no input, no ReLU on the non-pulse neurons, pulse neurons of the previous step set to 0.\n"
         "Colour: the same linear scale in every panel, clipped at ±15 (larger values have the full colour).  Coordinates of different modes are not comparable in size.", ha="center", fontsize=8.5)
fig.savefig(HERE.parent / "echo_example.png", dpi=110)
(HERE / "echo_example.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(l for l in out if l.startswith(("Example", "Comparator"))).replace("θ", "theta_"))
