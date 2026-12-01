"""One panel per mode m of the resting map A = W[o, o]: distribution over inputs of the mode
coordinate zeta_m = l_m^T h_9[o] at the final step t = 9, multiplied by the length ||r_m|| of the
mode's eigenvector, so that the values do not depend on how r_m is scaled.
Real modes: histogram.  Complex pairs: heat map (2D histogram, log colour scale) over the complex plane.
Inputs: iid N(0, 1).  Normalisation l_m^T W[o, 4] = 1, from mechanistic-report/hide/modes.py.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "mechanistic-report" / "hide"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from modes import IS_COMPLEX, LAM, NAMES, RIGHT, coords
from common import run, sample

TITLE = {"level": "level", "runner": "runner", "clock": "clock", "h2": "second harmonic",
         "alt": "alternating", "h3": "third harmonic", "short": "short clock",
         "trans": "transient", "echo": "echo"}
N_SEQ = 1_000_000
zeta = coords(run(sample(N_SEQ, 0))[:, -1])

fig, axes = plt.subplots(3, 3, figsize=(14, 12))
for ax, n in zip(axes.flat, NAMES):
    z, lam = zeta[n] * np.linalg.norm(RIGHT[n]), LAM[n]
    if IS_COMPLEX[n]:
        R = np.quantile(np.abs(z), 0.99)                # half-width of the square shown
        *_, im = ax.hist2d(z.real, z.imag, bins=150, range=[[-R, R], [-R, R]], cmap="viridis", norm=LogNorm(vmin=1))
        fig.colorbar(im, ax=ax, label="number of inputs (log scale)")
        ax.axhline(0, color="w", lw=0.5), ax.axvline(0, color="w", lw=0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Re $\\zeta_m\\,\\|r_m\\|$"), ax.set_ylabel("Im $\\zeta_m\\,\\|r_m\\|$")
        lam_txt = f"${abs(lam):.3f}\\,e^{{i\\,{np.degrees(np.angle(lam)):.2f}°}}$"
    else:
        z = z.real
        ax.hist(z, bins=150, range=tuple(np.quantile(z, [0.005, 0.995])), color="tab:blue")
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_xlabel("$\\zeta_m\\,\\|r_m\\|$"), ax.set_ylabel("number of inputs")
        lam_txt = f"${lam.real:.4f}$"
        print(f"{n:6s} median {np.median(z):9.3f}  mean {z.mean():9.3f}  sd {z.std():9.3f}")
    ax.set_title(f"{TITLE[n]}, $\\lambda_m$ = {lam_txt}")
fig.suptitle("$\\zeta_m\\,\\|r_m\\|$ at $t = 9$, with $\\zeta_m = \\ell_m^\\top h_9[o]$; "
             f"{N_SEQ:,} input sequences, iid $\\mathcal{{N}}(0,1)$")
fig.tight_layout()
fig.savefig(HERE.parent / "zeta_hist.png", dpi=150)
