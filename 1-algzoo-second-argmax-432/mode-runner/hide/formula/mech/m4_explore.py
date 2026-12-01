"""Third pass: decay of A and B with m applied to the whole coefficient, phase from the clock law with its 36 deg
first step, shapes of the sinusoid per configuration."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import AM, AS, cell_stats, free    # noqa: E402
from mforms import AF, BF, DG, E, MM, RAD, run    # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
young_A = (AM == 1) & ~DG
young_B = AF & (AS <= 1)
MM2 = np.maximum(MM - 2.0, 0)


def model(flags):
    """flags: set of strings.  'ph3': a phase per configuration; 'om': omega free; 'kink': clock phase with its 36 deg
    first step (phi(e) = 42.75 (e - 1) - 6.75 [e >= 2]); 'dec': A and B times rA^(m-2), rB^(m-2) for m >= 2;
    'kA': after, A gets -k * Ga * g; 'e1': after, B gets a bump at e = 1."""
    def f(p):
        om = p.get("om", 42.75)
        ph = om * (E - 1) - (6.75 * (E >= 2) if "kink" in flags else 0)
        psi = np.where(DG, p["pd"], np.where(AF, p["pa"], p["pb"])) if "ph3" in flags else p["psi"]
        g = np.cos(RAD * (ph - psi))
        A = np.where(DG, p["ad"] + p["Gd"] * g, p["a"] - p["dA"] * young_A - (p["k"] * p["Ga"] * g * AF if "kA" in flags else 0))
        B = np.where(DG, 0, p["b"] + np.where(AF, p["Ga"], p["Gb"]) * g - p["dB"] * young_B + (p["e1"] * AF * (E == 1) if "e1" in flags else 0))
        if "dec" in flags:
            A = np.where(DG, A, A * p["rA"] ** MM2)
            B = np.where(DG, B, B * p["rB"] ** MM2)
        return A, B
    names = ["a", "b", "ad", "Gd", "Ga", "Gb", "dA", "dB"] + (["pd", "pa", "pb"] if "ph3" in flags else ["psi"])
    for fl, nm in (("om", "om"), ("dec", "rA"), ("dec", "rB"), ("kA", "k"), ("e1", "e1")):
        names += [nm] if fl in flags else []
    st = dict(a=1.9, b=5.3, ad=5.6, Gd=1.75, Ga=1.3, Gb=1.5, dA=1.0, dB=1.0, psi=80, pd=80, pa=80, pb=80, rA=0.96, rB=0.98, om=42.75, k=0.3, e1=0.5)
    return dict(names=names, start=[st[n] for n in names], f=f)


for flags in ({"dec"}, {"dec", "kink"}, {"dec", "om"}, {"dec", "ph3"}, {"dec", "ph3", "kink"}, {"dec", "ph3", "om"},
              {"dec", "ph3", "kink", "kA"}, {"dec", "ph3", "kink", "e1"}, {"dec", "ph3", "kink", "kA", "e1"}):
    th, v, (A, B) = run(model(flags), s3, s4, "+".join(sorted(flags)))

Af, Bf = free(s3)
for name, g in (("diag", DG), ("after", AF), ("before", BF)):
    for lab, T, Tf in (("A", A, Af), ("B", B, Bf)):
        if name == "diag" and lab == "B":
            continue
        print(f"\n{name}, {lab}: model minus free, rows m, columns e = 1..9")
        for mm in range(0, 9):
            row = [f"{(T - Tf)[g & (E == ee) & (MM == mm)][0]:6.2f}" if (g & (E == ee) & (MM == mm)).any() else "     ." for ee in range(1, 10)]
            if any(r.strip() != "." for r in row):
                print(f"   m={mm}: " + " ".join(row))
