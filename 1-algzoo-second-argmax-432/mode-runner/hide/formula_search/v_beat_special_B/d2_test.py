"""Score the relaxed formulas (d2_relax_case<c>.json) and the direction-1 subset (fixed constants) on the test set
(seed 888, about 2.18M states per case).  Run: python -B d2_test.py <case>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from d2_free import fit, from_group, load, score  # noqa: E402

if __name__ == "__main__":
    case = int(sys.argv[1])
    qt = load("test", case)
    qf = load("fit", case, 200_000)
    spec = json.loads((HERE.parent / "spec.json").read_text())[str(case)]
    lead = json.loads((HERE.parent / f"results_case{case}.json").read_text())["k"]
    rep = json.loads((HERE / f"d2_relax_case{case}.json").read_text())
    out = {}
    for k, r in rep.items():
        lead_terms = [from_group(spec[g]) for g in lead[k][0]["groups"]]
        th, b = fit(qf, lead_terms, free=False)
        lead_mine = score(qt, lead_terms, th, b)
        best = r["relax"][0]
        terms = [from_group(spec[g]) for g in best["groups"]]
        s = score(qt, terms, np.array(best["th"]), np.array(best["beta"]))
        out[k] = dict(lead_on_my_test=lead_mine, relaxed=s, n_test=len(qt["y"]), formula=best["formula"],
                      nfit=best["nfit"], lead_nfit=lead[k][0]["groups"] and sum(T["ncol"] for T in lead_terms))
        print(f"case {case} k {k}: lead {100*lead_mine:.4f}% (its test2 {100*r['lead_test2']:.4f}%), relaxed "
              f"{100*s:.4f}% [{best['nfit']} fitted numbers vs {out[k]['lead_nfit']}]  {best['formula']}", flush=True)
    d1 = HERE / f"d1_case{case}.json"
    if d1.exists():
        for k, r in json.loads(d1.read_text()).items():
            terms = [from_group(spec[g]) for g in r["mine"]]
            th, b = fit(qf, terms, free=False)
            print(f"case {case} k {k} direction 1 subset {r['mine']}: test {100*score(qt, terms, th, b):.4f}% "
                  f"(fit-Gram {100*r['mine_fit']:.5f}% vs lead {100*r['lead_fit']:.5f}%)", flush=True)
    (HERE / f"d2_test_case{case}.json").write_text(json.dumps(out))
