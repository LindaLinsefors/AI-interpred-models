"""Best grid formula per k with the fitted numbers counted as the lead does: linear coefficients (2 for a cosine with a
free phase) plus every rate or frequency that is not one of the network's eigenvalues."""
import pickle
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EIG_R = {"0.735", "0.837", "0.9283", "-0.9283", "0.937", "0.951", "0.9735", "1", "1.01", "-1"}
EIG_W = {"42.75", "83.28", "124.8"}


def count(s):
    n = 0
    for term in s.split(" + "):
        n += 2 if "phase" in term else 1
        n += sum(1 for b in re.findall(r"\(?(-?[\d.]+)\)?\^", term) if b not in EIG_R)
        n += sum(1 for w in re.findall(r"COS\(([\d.e+-]+)deg", term) if w not in EIG_W)
    return n


for name in sys.argv[1:]:
    out = pickle.load(open(HERE / name, "rb"))
    print("==", name)
    for k, d in out.items():
        rows = sorted(d["rows"], key=lambda r: r["grid_fit"])
        g = rows[0]
        print(f"k={k}: lead {d['lead_test']:.4%} | grid {g['grid_test']:.4%} [{count(g['grid'])} numbers] | refined {g['ref_test']:.4%}")
        print("   ", g["grid"])
