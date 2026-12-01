"""Configuration 'below' (S_t < M_{t-2}): eq. 3 of formula_M_(t-1)_S_t.md with its five numbers refitted, against
eq. 3 as printed; and the coefficient of S+ in the young cells.  Run:  python -B refit_below_mpp.py > refit_below_mpp.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from explore_mpp import P, g, old                 # noqa: E402
from fdata_mpp import data, scores                # noqa: E402


def cols(q):
    M, S, aM, aS = P(q["M"]), P(q["S"]), q["aM"], q["aS"]
    e = np.abs(aS - aM)
    dec = 0.9735 ** np.maximum(np.minimum(aS, aM) - 2, 0)
    b = q["conf"] == 0
    return b[:, None] * np.column_stack([dec * M, dec * S, dec * S * g(e), dec * S * (e == 1), -1.0 * (aS <= 1) * S])   # aM >= 2 here, so no [aM = 1] term


if __name__ == "__main__":
    fit, test = data(2_000_000, 1), data(5_000_000, 2)
    c = np.round(np.linalg.lstsq(cols(fit), fit["y"] * (fit["conf"] == 0), rcond=None)[0], 2)
    print("refitted on 'below' (printed: 1.93, 5.04, 1.59, 1.17, 1.17):", c)
    for label, f in (("printed", old(test["M"], test["S"], test["aM"], test["aS"])), ("refitted", cols(test) @ c)):
        f = np.where(test["conf"] == 0, f, test["y"])          # other configurations exact, so only 'below' counts
        print(f"   {label}: variance left in 'below' {scores(f, test)[0]:.2%} of the total")
