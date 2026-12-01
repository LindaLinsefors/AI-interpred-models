"""One panel per mode m of the resting map A = W[o, o]: histogram over inputs of the vector norm
    || U[:, o] A p_m(h_9) ||_2 ,
where p_m(h) is the mode's part of the state: zeta_m r_m (real mode) or 2 Re(zeta_m r_m) (complex pair),
zeta_m = l_m^T h[o].  Inputs: iid N(0, 1), final states h_9.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "mechanistic-report" / "hide"))

import matplotlib.pyplot as plt
import numpy as np
from modes import A, IS_COMPLEX, LAM, NAMES, RIGHT, coords
from common import ORD, U, run, sample

TITLE = {"level": "level", "runner": "runner", "clock": "clock", "h2": "second harmonic",
         "alt": "alternating", "h3": "third harmonic", "short": "short clock",
         "trans": "transient", "echo": "echo"}
N_SEQ = 200_000
UA = U[:, ORD] @ A
zeta = coords(run(sample(N_SEQ, 0))[:, -1])

fig, axes = plt.subplots(3, 3, figsize=(13, 9))
for ax, n in zip(axes.flat, NAMES):
    v = UA @ RIGHT[n]                                   # (10,), complex for pairs
    piece = np.outer(zeta[n], v)                        # (N_SEQ, 10)
    piece = 2 * piece.real if IS_COMPLEX[n] else piece.real
    norm = np.linalg.norm(piece, axis=1)
    hi = np.quantile(norm, 0.995)
    for nm, c, lab in [(norm, "tab:blue", "indices 0–9"),
                       (np.linalg.norm(piece[:, :9], axis=1), "tab:orange", "indices 0–8")]:
        print(f"{n:6s} {lab}  median {np.median(nm):9.4f}  mean {nm.mean():9.4f}")
        ax.hist(nm, bins=100, range=(0, hi), color=c, alpha=0.55,
                label=f"{lab}, median {np.median(nm):.3g}")
        ax.axvline(np.median(nm), color=c, ls="--", lw=1.5)
    lam = LAM[n]
    lam_txt = (f"${abs(lam):.3f}\\,e^{{i\\,{np.degrees(np.angle(lam)):.2f}°}}$" if IS_COMPLEX[n]
               else f"${lam.real:.4f}$")
    ax.set_title(f"{TITLE[n]}, $\\lambda_m$ = {lam_txt}")
    ax.legend()
for ax in axes[-1]:
    ax.set_xlabel("$\\|U[:,o]\\,W_{hh}[o,o]\\,p_m(h_9)\\|$")
for ax in axes[:, 0]:
    ax.set_ylabel("number of inputs")
fig.tight_layout()
fig.savefig(HERE.parent / "mode_norm_hist.png", dpi=150)
