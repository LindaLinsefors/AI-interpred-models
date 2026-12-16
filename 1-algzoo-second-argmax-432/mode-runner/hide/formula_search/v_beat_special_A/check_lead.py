"""Sanity check: the lead's front formulas (k = 1..5) refitted on my fit set and scored on my test set."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cellfit import VALS, Stats, fit_beta, load, score  # noqa: E402

spec = json.loads((HERE.parent / "spec.json").read_text())


def lead_gspec(c, groups):
    sp = spec[str(c)]
    return [(2 * VALS.index(sp[g]["value"]) + (0 if sp[g]["sign"] > 0 else 1), [("lead", f) for f in sp[g]["cols"]])
            for g in groups]


if __name__ == "__main__":
    stats = {}
    for c in (0, 1, 2):
        sf, stt = Stats(*load("fit", c)), Stats(*load("test", c))
        stats[c] = (sf, stt)
        res = json.loads((HERE.parent / f"results_case{c}.json").read_text())
        print(f"case {c}: fit n {sf.n}, test n {stt.n}, cells {len(sf.cnt)}/{len(stt.cnt)}; free cells, all parts: "
              f"fit {sf.free_cells(list(range(16))):.3%} test {stt.free_cells(list(range(16))):.3%}", flush=True)
        for k in range(1, 6):
            row = res["k"][str(k)][0]
            gs = lead_gspec(c, row["groups"])
            beta, fitv = fit_beta(sf, gs)
            print(f"  k={k}: lead test2 {row['test2']:.4%} | refit on mine: fit {fitv:.4%} test {score(stt, gs, beta):.4%}"
                  f" | lead's beta on my test {score(stt, gs, np.array(row['beta'])):.4%}", flush=True)
    pickle.dump(stats, open(HERE / "stats.pkl", "wb"))
