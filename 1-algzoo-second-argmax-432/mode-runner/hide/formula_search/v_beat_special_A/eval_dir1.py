"""Score subsets of the lead's candidate groups: coefficients from the lead's fit Gram (seed 1), variance left on my
test set (seed 43), next to the lead's front formula of the same size.  Run: python -B eval_dir1.py <case> <k> g1,g2,...
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from cellfit import score  # noqa: E402
from check_lead import lead_gspec, spec  # noqa: E402
from fs_search import Searcher  # noqa: E402

case, k = int(sys.argv[1]), int(sys.argv[2])
subs = [[int(x) for x in a.split(",")] for a in sys.argv[3:]]
d = dict(np.load(HERE / "grams" / f"gram_c{case}_s1.npz"))
s = Searcher(d["G"], d["b"], float(d["yy"]), d["gid"])
var_n = float(d["yy"] - d["sy"] ** 2 / d["n"])
stt = pickle.load(open(HERE / "stats.pkl", "rb"))[case][1]
lead = json.loads((HERE.parent / f"results_case{case}.json").read_text())["k"][str(k)][0]
for name, sub in [("lead", lead["groups"])] + [("new", x) for x in subs]:
    beta = s.beta(sub)
    gs = lead_gspec(case, sub)
    print(f"{name} {sub}: fit {s.rss(sub) / var_n:.4%}, my test {score(stt, gs, beta):.4%}, coefs {np.round(beta, 4).tolist()}")
    for g in sub:
        print("    ", spec[str(case)][g]["value"], spec[str(case)][g]["sign"], spec[str(case)][g]["label"])
