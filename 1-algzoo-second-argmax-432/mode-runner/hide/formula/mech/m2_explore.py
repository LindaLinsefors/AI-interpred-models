"""First pass over mechanism-shaped forms (fit seed 3, validation seed 4; variance left = validation MSE / Var(y))."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import AM, AS, LAM, cell_stats, free    # noqa: E402
from mforms import AF, BF, DG, E, MM, cosg, run    # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
Z = np.zeros((10, 10))
one = lambda v: Z + v
young_A = (AM == 1) & ~DG                       # neuron 5 has not yet written for the maximum
young_B = AF & (AS <= 1)                        # ... nor for a runner-up that arrived after it


def F(cos_on_S, dec=False, young=False, kA=False, sep=False):
    def f(p):
        g = cosg(p) * (LAM ** MM if dec else 1)
        Gd, Ga, Gb = (p["Gd"], p["Ga"], p["Gb"]) if sep else (p["G"],) * 3
        A = np.where(DG, p["ad"] + Gd * g, p["a"])
        B = np.where(DG, 0, p["b"] + np.where(AF, Ga, Gb) * g)
        if young:
            A = A - p["dA"] * young_A
            B = B - p["dB"] * young_B
        if kA:
            A = A - p["k"] * Ga * g * AF
        return A, B
    names = ["a", "b", "ad", "psi"] + (["Gd", "Ga", "Gb"] if sep else ["G"]) + (["dA", "dB"] if young else []) + (["k"] if kA else [])
    start = dict(a=1.6, b=5.7, ad=5.5, psi=120, G=1.5, Gd=1.9, Ga=1.5, Gb=1.5, dA=1.2, dB=1.2, k=0.3)
    return dict(names=names, start=[start[n] for n in names], f=f)


m0 = dict(names=["a", "b", "ad"], start=[1.6, 5.7, 6.2], f=lambda p: (np.where(DG, p["ad"], p["a"]), np.where(DG, 0, one(p["b"]))))
run(m0, s3, s4, "F0 values only")
run(F(True), s3, s4, "F1 one cos, shared amplitude")
run(F(True, sep=True), s3, s4, "F2 one cos, amplitude per configuration")
run(F(True, dec=True, sep=True), s3, s4, "F2l  ... with lambda^m on the cos")
run(F(True, dec=True, sep=True, young=True), s3, s4, "F3 + young pulse terms")
th, v, (A, B) = run(F(True, dec=True, sep=True, young=True, kA=True), s3, s4, "F4 + after: cos x (S - k Mp)")
Af, Bf = free(s3)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print("\nF4 minus free cells:  A (rows aMp 1..9, columns aS 0..9)")
print((A - Af)[1:])
print("B")
print(np.where(DG, np.nan, B - Bf)[1:])
