"""Step 10: stability of the selected terms.  The search of select_final.py (readable vocabulary, beam width 150 plus
swap search, omega = 42.75 deg and 38 deg) is repeated with the roles of the two data sets swapped: select and fit on
val (seeds 400..407), score on train (seeds 300..315).  Prints the sets found both ways and their overlap.

Run:  python -B stability.py > stability.txt
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import A, MASKS, beam, columns, dictionary, fit, label, left, load, swap_refine     # noqa: E402

MASKS["young"] = A["m"] <= 1
MASKS["after01"] = A["after"] & (A["m"] <= 1)
USE = ("all", "after", "before", "diag", "beforeD", "young", "after01", "before1", "m0", "m2", "Mp1", "Mp2")
W1, W2 = load("train"), load("val")
for om in (42.75, 38):
    terms = dictionary((om,), (0.9735,), masks=USE, values=("Mp+", "S+", "1"), harmonics=(1, 2, 3), extra=False)
    Z1, Z2 = columns(W1, [(t["value"], t["g"]) for t in terms]), columns(W2, [(t["value"], t["g"]) for t in terms])
    found = {}
    for name, (Wa, Za, Wb, Zb) in {"select on train": (W1, Z1, W2, Z2), "select on val": (W2, Z2, W1, Z1)}.items():
        found[name] = {k: swap_refine(Wa, Za, sel) for k, sel in beam(Wa, Za, 16, width=150).items() if k in (3, 5, 8, 12, 16)}
    for k in (3, 5, 8, 12, 16):
        s1, s2 = set(found["select on train"][k]), set(found["select on val"][k])
        sc = {}
        for name, sel in (("train", sorted(s1)), ("val", sorted(s2))):
            c = fit(W1, Z1[:, sel]) if name == "train" else fit(W2, Z2[:, sel])
            sc[name] = (left(W2, Z2[:, sel], c) if name == "train" else left(W1, Z1[:, sel], c))
        print(f"\nomega {om}, {k} terms: {len(s1 & s2)} in common.  Selected on train, scored on val: {sc['train']:.3%};"
              f" selected on val, scored on train: {sc['val']:.3%}")
        for j in sorted(s1 | s2, key=lambda j: label(terms[j])):
            print(f"   {'T' if j in s1 else ' '}{'V' if j in s2 else ' '}  {label(terms[j])}")
