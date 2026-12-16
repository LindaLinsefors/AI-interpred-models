"""Print the best extended-set formula per k (grid and refined) against the lead's front on my test set."""
import pickle
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
for name in sys.argv[1:]:
    out = pickle.load(open(HERE / name, "rb"))
    print("==", name)
    for k, d in out.items():
        g = min(d["rows"], key=lambda r: r["grid_fit"])
        r = min(d["rows"], key=lambda r: r["ref_fit"])
        print(f"k={k}: lead test {d['lead_test']:.4%} | grid test {g['grid_test']:.4%} ({g['n_grid']}) | refined test {r['ref_test']:.4%} ({r['n_ref']})")
        print("   grid:", g["grid"])
        print("   ref: ", r["ref"])
