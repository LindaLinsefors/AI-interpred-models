"""Runner, 2026-12-30. Summary of o19_cuts.json (the search of o19_cuts.py / cutlib.py for 69 networks on Modal).  Output: o19_summary.txt"""
import json

import numpy as np

from nets import HERE

R = json.loads((HERE / "o19_cuts.json").read_text(encoding="utf-8")); out = []; bands = [("ours", lambda r: r["net"] == 0), (">= 0.95", lambda r: r["net"] and r["acc"] >= .95), ("0.93-0.95", lambda r: r["net"] and .93 <= r["acc"] < .95), ("0.90-0.93", lambda r: r["net"] and .90 <= r["acc"] < .93)]
q = lambda v: f"{np.median(v):.2f} [{np.quantile(v, .1):.2f}, {np.quantile(v, .9):.2f}]"
ceil = lambda r: [r["full"][0], r["full"][1], r["full"][2], r["full"][3]]
out += ["share that follows B on fresh pairs; median [10%, 90%] over networks.  'worst other' = largest share of a job done by a group that shouldn't", "band        pointer/demand   n   exchanged now: list     exchanged then: pointer   runner-up now: list     maximum then: pointer    maximum then: both      newest                  max's value             worst other          all four jobs >= 0.9"]
for nm, f in bands:
    for d, k in ((2, 0), (3, 0), (4, 0), (4, 1), (6, 1)):
        r = [x for x in R if f(x) and x["dp"] == d and x["demand"] == k]; g = lambda key: q([x[key] for x in r]); four = [min(x["ex_now"], x["ex_then"], x["ru_now"], x["new"], x["xmax"]) >= .9 and max(x["ex_now_o"], x["ex_then_o"], x["new_o"], x["xmax_o"]) < .1 for x in r]
        out.append(f"{nm:11s} {d} / {k}          {len(r):3d}   " + "       ".join(g(z) for z in ("ex_now", "ex_then", "ru_now", "max_then_p", "max_then_both", "new", "xmax")) + f"       {q([max(x['ex_now_o'], x['ex_then_o'], x['new_o'], x['xmax_o']) for x in r])}    {np.mean(four):.2f}")
out += ["", "ceiling (everything from B): exchanged now, then, runner-up now, maximum then: " + ", ".join(q([ceil(x)[i] for x in R if x["net"]]) for i in range(4))]
r = [x for x in R if x["net"] and x["demand"] == 0]; out.append("detector's error (threshold against M), median over networks: " + q([x["det_err"] for x in r]) + ";  neurons on in calm states: " + q([x["n"] for x in r]))
for z in ((574, 3, 0), (574, 4, 1), (0, 2, 0), (0, 4, 1), (0, 6, 1)):
    for x in R:
        if (x["net"], x["dp"], x["demand"]) == z:
            out.append(f"net {z[0]}, pointer {z[1]}, demand {z[2]}, seed {x['seed']}: list now {x['ex_now']:.2f} / {x['ru_now']:.2f}, pointer then {x['ex_then']:.2f}, maximum then: pointer {x['max_then_p']:.2f}, list {x['max_then_l']:.2f}, both {x['max_then_both']:.2f}; newest {x['new']:.2f}; max's value {x['xmax']:.2f}; loss {x['loss']:.2f}")
txt = "\n".join(out); print(txt); (HERE / "o19_summary.txt").write_text(txt + "\n", encoding="utf-8")
