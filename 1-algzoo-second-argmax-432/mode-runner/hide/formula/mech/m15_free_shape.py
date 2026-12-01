"""How much does the cosine shape cost?  Replace g(e) by a free table of 9 numbers (shared by the configurations, or
one per configuration), keep everything else of the 6-parameter model (e = 1 bump tied to the pulse step, k).
Also a second harmonic of the clock, shared.  Fit seed 3, validation seed 4."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import AM, AS, LAM, VAR_Y, cell_stats, fit, mse    # noqa: E402
from mforms import AF, BF, DG, E, MM, RAD                    # noqa: E402

s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
PSI = 180 - 108.2 + 6.75
MM2 = np.maximum(MM - 2.0, 0)
dec = LAM ** MM2
Ei = E.astype(int)


def make(shape, per_config=False, harm2=False, launch=False):
    """shape: 'free' (table) or 'cos'.  Returns names, start, f."""
    confs = ("d", "a", "b") if per_config else ("",)
    names = ["a", "b", "ad", "dA", "k"]
    if shape == "free":
        names += [f"g{c}{e}" for c in confs for e in range(1, 10)]
    else:
        names += ["G"] + (["G2", "p2"] if harm2 else [])

    def f(p):
        def g(c):
            if shape == "free":
                tab = np.array([0.0] + [p[f"g{c}{e}"] for e in range(1, 10)])
                return tab[Ei]
            out = p["G"] * np.cos(RAD * (42.75 * (E - 1) - PSI))
            if launch:
                out = np.where(E == 1, p["G"], out)
            if harm2:
                out = out + p["G2"] * np.cos(RAD * (2 * 42.75 * (E - 1) - p["p2"]))
            return out
        gd, ga, gb = (g("d"), g("a"), g("b")) if per_config else (g(""),) * 3
        yA = (AM == 1)
        if launch:
            A = np.where(DG, p["ad"] + gd - p["dA"] * yA, np.where(AF, (p["a"] - p["dA"] * yA - p["k"] * ga * (E >= 2)) * dec,
                                                                    (p["a"] - p["dA"] * yA) * dec))
            B = np.where(DG, 0, np.where(AF, p["b"] + ga - p["dA"] * (AS <= 1), p["b"] + gb) * dec)
        else:
            A = np.where(DG, p["ad"] + gd, np.where(AF, (p["a"] - p["dA"] * (yA & ~DG) - p["k"] * ga) * dec, (p["a"] - p["dA"] * (yA & ~DG)) * dec))
            B = np.where(DG, 0, np.where(AF, p["b"] + ga - p["dA"] * (AS <= 1) + p["dA"] * (E == 1), p["b"] + gb + p["dA"] * (E == 1)) * dec)
        return A, B
    st = dict(a=2.0, b=4.9, ad=5.6, dA=1.16, k=0.15, G=1.77, G2=0.1, p2=0.0)
    start = [st.get(n, 0.5) for n in names]
    return names, start, f


def score(label, **kw):
    names, start, f0 = make(**kw)
    f = lambda th: f0(dict(zip(names, th)))
    th, _ = fit(f, np.array(start), s3)
    A, B = f(th)
    exc = {k: mse(s4, A, B, g) * s4["n"][g].sum() / s4["n"].sum() / VAR_Y for k, g in (("diag", DG), ("after", AF), ("before", BF))}
    print(f"{label:52s} {len(th):2d} par  validation {mse(s4, A, B) / VAR_Y:.3%}  (diag {exc['diag']:.2%}, after {exc['after']:.2%}, "
          f"before {exc['before']:.2%})")
    print("      " + ", ".join(f"{n} {x:.3g}" for n, x in zip(names, th)))


score("cosine (6-parameter model)", shape="cos")
score("cosine + shared second harmonic", shape="cos", harm2=True)
score("free shared shape g(1..9)", shape="free")
score("free shape per configuration", shape="free", per_config=True)
score("launch: cosine (6-parameter launch model)", shape="cos", launch=True)
score("launch: free shared shape", shape="free", launch=True)
score("launch: free shape per configuration", shape="free", per_config=True, launch=True)
