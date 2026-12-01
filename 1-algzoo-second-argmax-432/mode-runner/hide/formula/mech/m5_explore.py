"""Fourth pass: pulse timing as one rule for both inputs.  Neuron 5 writes an input two steps after it arrived, so
an input of age 1 (or 0) lacks that write: the maximum when aMp = 1 (also on the diagonal), the runner-up when it
arrived after the maximum and aS <= 1.  Does this remove the need for the 36 deg kink and the e = 1 bump?"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import AM, AS, cell_stats, free    # noqa: E402
from mforms import AF, BF, DG, E, MM, RAD, run    # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
young_B = AF & (AS <= 1)
MM2 = np.maximum(MM - 2.0, 0)


def model(flags):
    def f(p):
        om = p.get("om", 42.75)
        ph = om * (E - 1) - (6.75 * (E >= 2) if "kink" in flags else 0)
        psi = np.where(DG, p["pd"], np.where(AF, p["pa"], p["pb"])) if "ph3" in flags else p["psi"]
        g = np.cos(RAD * (ph - psi))
        yA = (AM == 1) & (True if "ydiag" in flags else ~DG)
        dAd = p.get("dAd", p["dA"])
        A = np.where(DG, p["ad"] + p["Gd"] * g - dAd * yA, p["a"] - p["dA"] * yA)
        B = np.where(DG, 0, p["b"] + np.where(AF, p["Ga"], p["Gb"]) * g - p["dB"] * young_B
                     + (p["e1"] * AF * (E == 1) if "e1" in flags else 0))
        if "dec" in flags:
            A = np.where(DG, A, A * p["rA"] ** MM2)
            B = np.where(DG, B, B * p["rB"] ** MM2)
        return A, B
    names = ["a", "b", "ad", "Gd", "Ga", "Gb", "dA", "dB"] + (["pd", "pa", "pb"] if "ph3" in flags else ["psi"])
    for fl, nm in (("om", "om"), ("dec", "rA"), ("dec", "rB"), ("e1", "e1"), ("dAd", "dAd")):
        names += [nm] if fl in flags else []
    st = dict(a=1.9, b=5.3, ad=5.6, Gd=1.75, Ga=1.3, Gb=1.5, dA=1.0, dB=1.0, psi=80, pd=80, pa=80, pb=80, rA=0.96, rB=0.98, om=42.75,
              e1=0.5, dAd=1.0)
    return dict(names=names, start=[st[n] for n in names], f=f)


for flags in ({"dec", "ph3"}, {"dec", "ph3", "ydiag"}, {"dec", "ph3", "ydiag", "dAd"}, {"dec", "ph3", "kink"}, {"dec", "ph3", "kink", "ydiag"},
              {"dec", "ph3", "ydiag", "om"}, {"dec", "ph3", "ydiag", "e1"}, {"dec", "ph3", "ydiag", "om", "e1"},
              {"dec", "ph3", "kink", "ydiag", "e1"}, {"dec", "ydiag", "e1"}, {"dec", "ydiag", "e1", "om"}):
    th, v, (A, B) = run(model(flags), s3, s4, "+".join(sorted(flags)))
