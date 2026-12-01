"""Second pass: phases per configuration, decay of the quiet coefficients, residuals by (configuration, e, m)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import AM, AS, LAM, cell_stats, free    # noqa: E402
from mforms import AF, BF, DG, E, MM, RAD, run    # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
young_A = (AM == 1) & ~DG
young_B = AF & (AS <= 1)


def G(sep_phase=False, decA=False, decB=False, om_free=False, decG=False):
    def f(p):
        om = p.get("om", 42.75)
        psi = np.where(DG, p["pd"], np.where(AF, p["pa"], p["pb"])) if sep_phase else p["psi"]
        g = np.cos(RAD * (om * E - psi)) * (LAM ** MM if decG else 1)
        A = np.where(DG, p["ad"] + p["Gd"] * g, p["a"] * (p["rA"] ** (AM - 2.0) if decA else 1))
        B = np.where(DG, 0, (p["b"] + np.where(AF, p["Ga"], p["Gb"]) * g) * (p["rB"] ** np.maximum(MM - 2.0, 0) if decB else 1))
        return A - p["dA"] * young_A, B - p["dB"] * young_B
    names = ["a", "b", "ad", "Gd", "Ga", "Gb", "dA", "dB"] + (["pd", "pa", "pb"] if sep_phase else ["psi"])
    names += (["rA"] if decA else []) + (["rB"] if decB else []) + (["om"] if om_free else [])
    st = dict(a=1.9, b=5.3, ad=5.6, Gd=1.75, Ga=1.3, Gb=1.5, dA=1.0, dB=1.0, psi=104, pd=104, pa=104, pb=104, rA=0.97, rB=0.98, om=42.75)
    return dict(names=names, start=[st[n] for n in names], f=f)


run(G(), s3, s4, "F3 (as before)")
run(G(om_free=True), s3, s4, "F3, omega free")
run(G(sep_phase=True), s3, s4, "F3, phase per configuration")
run(G(decA=True), s3, s4, "F3, A decays rA^(aMp-2)")
run(G(decB=True), s3, s4, "F3, B decays rB^(m-2)")
run(G(decA=True, decB=True), s3, s4, "F3, both decay")
run(G(decA=True, decB=True, sep_phase=True), s3, s4, "F3, both decay, phase per configuration")
th, v, (A, B) = run(G(decA=True, decB=True, sep_phase=True, om_free=True), s3, s4, "F3, both decay, phases, omega free")

Af, Bf = free(s3)
e, m = E, MM
for name, g in (("diag", DG), ("after", AF), ("before", BF)):
    for lab, T, Tf in (("A", A, Af), ("B", B, Bf)):
        if name == "diag" and lab == "B":
            continue
        print(f"\n{name}, {lab}: model minus free, rows m, columns e = 1..9")
        for mm in range(0, 9):
            row = [f"{(T - Tf)[g & (e == ee) & (m == mm)][0]:6.2f}" if (g & (e == ee) & (m == mm)).any() else "     ." for ee in range(1, 10)]
            if any(r.strip() != "." for r in row):
                print(f"   m={mm}: " + " ".join(row))
