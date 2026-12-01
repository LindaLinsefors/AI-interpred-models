"""Step 5: beam search in a small, readable vocabulary, to see how much readability costs.

Value factors Mp+, S+, 1 (no negative parts).  Masks: all; after (aS < aMp); before (aS > aMp); diag (aS = aMp);
beforeD (before or diag); young (m <= 1); after01 (after, m <= 1); before1 (before, m = 1); m0; m2 (m >= 2);
Mp1 (aMp = 1); Mp2 (aMp >= 2).  Shapes: 1, cos and sin of omega e and of 2 omega e, rho^m, rho^aMp,
rho^m cos(omega e), rho^m sin(omega e).  Compared with the front of select_beam.py (5 value factors, 19 masks, 3 harmonics).

Run:  python -B select_clean.py > select_clean.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib     # noqa: E402
from lib import A, beam, columns, dictionary, fit, label, left, load, n_consts     # noqa: E402

lib.MASKS["young"] = A["m"] <= 1
lib.MASKS["after01"] = A["after"] & (A["m"] <= 1)
MASKS = ("all", "after", "before", "diag", "beforeD", "young", "after01", "before1", "m0", "m2", "Mp1", "Mp2")
Wt, Wv = load("train"), load("val")
KMAX = 20
for values in (("Mp+", "S+", "1"), ("Mp+", "S+", "Mp", "S", "1")):
    for om in (38, 40, 42.75):
        for rho in (0.9735,):
            terms = dictionary((om,), (rho,), masks=MASKS, values=values, harmonics=(1, 2), extra=False)
            Zt = columns(Wt, [(t["value"], t["g"]) for t in terms])
            Zv = columns(Wv, [(t["value"], t["g"]) for t in terms])
            res = {}
            for k, sel in beam(Wt, Zt, KMAX, width=60).items():
                c = fit(Wt, Zt[:, sel])
                res[k] = (sel, c, left(Wv, Zv[:, sel], c), k + n_consts(terms, sel))
            print(f"values {values}, omega {om}, rho {rho} ({len(terms)} terms): val left, k = 2..{KMAX}: "
                  + " ".join(f"{res[k][2] * 100:.3f}" for k in range(2, KMAX + 1)), flush=True)
            if values == ("Mp+", "S+", "1") and om in (40, 42.75):
                for k in (3, 4, 5, 6, 8, 10, 12, 14, 16):
                    sel, c, lv, p = res[k]
                    print(f"\n  {k} amplitudes, {p} parameters, val {lv:.4%}:")
                    for j, a in sorted(zip(sel, c), key=lambda z: (terms[z[0]]["value"], terms[z[0]]["mask"])):
                        print(f"    {a:+9.4f}  {label(terms[j])}")
                print()
