"""Two heat maps of the mode basis of full_account.py on the 13 non-pulse neurons, side by side in one file,
plots/synthesis_matrix.png (Linda's request, 2026-12-16).

left : SYNTHESIS, modes -> neurons.  Column = the pattern one mode makes on the neurons.
right: ANALYSIS,  neurons -> modes.  Column = the weights with which one mode's coordinate is read from the neurons
       (added 2026-12-16 at Linda's request).
Same layout in both: rows = neurons in the order of weights_grouped.png, columns = modes by name (2026-12-16; the
old figure with m0..m12 is plots/more_plots/synthesis_matrix_m_numbers.png).  The echo's sign is the one of
weights_modes.png (plot_weights_modes.SIGN).  The numbers are the matrix entries; the colour is the entry relative to
the largest of its column, so that every mode uses the full colour range (sizes are not comparable between modes:
they depend on how each mode is scaled).

Run: python -B plot_synthesis.py
"""
import sys, os
sys.dont_write_bytecode = True
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'reverse-engineered-networks', '1-algzoo-second-argmax-432', 'code'))
import full_account as fa
from plot_weights import ORDER, UNIT_COLOR  # same neuron order/colours as weights_grouped.png
from plot_weights_modes import MODE_NAMES, SIGN, MODE_COLOR

rows = [fa.ORDINARY.index(u) for u in ORDER if u in fa.ORDINARY]
neurons = [fa.ORDINARY[r] for r in rows]
S = (fa.SYNTHESIS * SIGN)[rows]                      # (neuron, mode)
A = (fa.ANALYSIS * SIGN[:, None]).T[rows]            # (neuron, mode): coordinate_k = sum_n A[n, k] h[n]
assert np.allclose((fa.ANALYSIS * SIGN[:, None]) @ (fa.SYNTHESIS * SIGN), np.eye(13), atol=1e-9)


def draw(ax, M, title):
    rel = M / np.abs(M).max(0)
    im = ax.imshow(rel, cmap='RdBu_r', vmin=-1, vmax=1)
    for r in range(13):
        for c in range(13):
            ax.text(c, r, f'{M[r, c]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if abs(rel[r, c]) > 0.6 else 'black')
    ax.set_xticks([np.mean(g) for g in fa.GROUPS], MODE_NAMES, fontsize=8.5, rotation=90)
    for t in ax.get_xticklabels():
        t.set_color(MODE_COLOR); t.set_fontweight('bold')
    ax.xaxis.tick_top()
    k = 0
    for g in fa.GROUPS:                              # eigenvalue under each mode (pairs: complex value and modulus)
        a = fa.POLES[k]; k += 1
        if len(g) == 1:
            label = f'{a:.2f}'
        else:
            b = fa.POLES[k]; k += 1
            label = f'{a:.2f}±{abs(b):.2f}i\n|{abs(complex(a, b)):.2f}|'
        ax.text(np.mean(g), 12.7, label, ha='center', va='top', fontsize=7.5)
    for g in fa.GROUPS[:-1]:
        ax.axvline(g[-1] + 0.5, color='k', lw=1.5)
    ax.set_yticks(range(13), [str(u) for u in neurons])
    for t, u in zip(ax.get_yticklabels(), neurons):
        t.set_color(UNIT_COLOR[u]); t.set_fontweight('bold')
    n_comp = sum(UNIT_COLOR[u] == UNIT_COLOR[ORDER[0]] for u in neurons)
    ax.axhline(n_comp - 0.5, color='k', lw=1.5)
    ax.set_xlabel('eigenvalue of each mode (pairs: complex value and modulus)', labelpad=30)
    ax.set_ylabel('neuron  (blue: comparators, grey: the other nine non-pulse neurons)')
    ax.set_title(title, fontsize=10.5, pad=12)
    return im


fig, axes = plt.subplots(1, 2, figsize=(18, 7.8))
draw(axes[0], S, "Which neurons a mode lives on:\nh[non-pulse] = Σ_k (column k) · (coordinate of mode k)")
im = draw(axes[1], A, "Which neurons a mode's coordinate is read from:\ncoordinate of mode k = Σ_n (column k)[n] · h[n]")
fig.tight_layout()
fig.colorbar(im, ax=axes, shrink=0.8, pad=0.015, label='entry relative to the largest of its column')
fig.savefig(os.path.join(HERE, '..', 'plots', 'synthesis_matrix.png'), dpi=150, bbox_inches='tight')
