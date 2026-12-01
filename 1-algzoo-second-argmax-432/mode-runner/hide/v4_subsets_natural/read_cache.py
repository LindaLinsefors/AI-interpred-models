"""Written by the lead: the agent's first Modal run finished and left its raw results, but its second run
(which the newer report() in run_modal.py expects) was stopped.  This prints the regression part of the
first run: for every subset the held-out mean squared residual (an upper bound on V) of the configuration
with the lowest validation error, and the nearest-neighbour levels as stored.

    python -B read_cache.py <folder with v4_subsets_natural_results.pkl>  >  read_cache.txt
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
R = pickle.loads((Path(sys.argv[1]) / "v4_subsets_natural_results.pkl").read_bytes())
main = {}
for o in R["fits"]:
    if o["n_train"] == 1_000_000:
        main.setdefault("+".join(o["q"]), {})[o["config"]] = o
print("regression (least squares on the features, then gradient-boosted trees on its residual); 8M training states, 8M test states")
print(f"{'fixed':12s}{'linear':>9s}{'best config':>13s}{'test MSE':>10s}{'s.e.':>8s}{'/ Var(y)':>10s}")
for s, o in main.items():
    pick = min(o, key=lambda c: o[c]["val"])
    t = np.asarray(o[pick]["test"], float)
    print(f"{s:12s}{o[pick]['lin_test']:9.4f}{pick:>13s}{t.mean():10.4f}{t.std(ddof=1) / np.sqrt(len(t)):8.4f}{t.mean() / o[pick]['var_y']:10.4f}")
print("\nnearest neighbours, as stored (first entries of each level):")
for o in R["nn"]:
    print("+".join(o["q"]), [tuple(np.round(l[:2], 4)) for l in o["levels"]])
