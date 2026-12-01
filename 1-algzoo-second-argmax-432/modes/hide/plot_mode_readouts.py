"""One panel per mode of the resting map A = W[o, o]:
U[:, o] r_m (solid) and U[:, o] A r_m (dotted) against the index of the score vector.
Complex modes: real and imaginary parts in different colours.
Writes two figures: all ten indices, and the same with the last index (9) left out.
Eigenvectors r_m and their normalisation (l_m^T W[o, 4] = 1) come from mechanistic-report/hide/modes.py.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "mechanistic-report" / "hide"))

import matplotlib.pyplot as plt
import numpy as np
from modes import A, IS_COMPLEX, LAM, NAMES, RIGHT
from common import ORD, U

TITLE = {"level": "level", "runner": "runner", "clock": "clock", "h2": "second harmonic",
         "alt": "alternating", "h3": "third harmonic", "short": "short clock",
         "trans": "transient", "echo": "echo"}
RE, IM = "tab:blue", "tab:orange"
Uo = U[:, ORD]


def draw(n_idx, fname):
    """Plot the first n_idx entries of the two vectors for every mode."""
    idx = np.arange(n_idx)
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for ax, n in zip(axes.flat, NAMES):
        r, lam = RIGHT[n], LAM[n]
        now, nxt = (Uo @ r)[:n_idx], (Uo @ A @ r)[:n_idx]
        assert np.allclose(nxt, lam * now)
        parts = [("Re", np.real, RE), ("Im", np.imag, IM)] if IS_COMPLEX[n] else [("", np.real, RE)]
        for lab, f, c in parts:
            ax.plot(idx, f(now), "-o", color=c, ms=4, label=f"{lab} $U[:,o]\\,r_m$".strip())
            ax.plot(idx, f(nxt), ":o", color=c, ms=4, mfc="none", lw=2,
                    label=f"{lab} $U[:,o]\\,W_{{hh}}[o,o]\\,r_m$".strip())
        ax.axhline(0, color="0.7", lw=0.8, zorder=0)
        lam_txt = (f"${abs(lam):.3f}\\,e^{{i\\,{np.degrees(np.angle(lam)):.2f}°}}$" if IS_COMPLEX[n]
                   else f"${lam.real:.4f}$")
        ax.set_title(f"{TITLE[n]}, $\\lambda_m$ = {lam_txt}")
        ax.set_xticks(idx)
    for ax in axes[-1]:
        ax.set_xlabel("index of the vector (row of $U$)")
    for ax in axes[:, 0]:
        ax.set_ylabel("value")
    fig.legend(*axes[0, 2].get_legend_handles_labels(), loc="upper center", ncol=4,
               title="real modes have only the real part")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE.parent / fname, dpi=150)


draw(10, "mode_readouts.png")
draw(9, "mode_readouts_no9.png")
