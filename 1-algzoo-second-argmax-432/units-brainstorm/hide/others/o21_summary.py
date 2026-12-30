"""Runner, 2026-12-30. Summary of o21_later.json: do the parts found by the search keep their meaning for one and two more low inputs?   Output: o21_summary.txt"""
import json

import numpy as np

from nets import HERE

R = [r for r in json.loads((HERE / "o21_later.json").read_text(encoding="utf-8")) if "error" not in r]; q = lambda v: f"{np.median(v):.2f} [{np.quantile(v, .1):.2f}, {np.quantile(v, .9):.2f}]"; out = ["behaviour that follows B when the part is swapped after 9 inputs and k more low inputs are read; median [10%, 90%];  kept = is the difference between A and B still in that part (1 yes, 0 no)"]
for d in (2, 3):
    for nm, f in (("ours", lambda r: r["net"] == 0), ("68 others", lambda r: r["net"] > 0), ("  of these >= 0.95", lambda r: r["net"] > 0 and r["acc"] >= .95)):
        r = [x for x in R if x["dp"] == d and f(x)]; out.append(f"pointer of {d} numbers, {nm} (n {len(r)})")
        for key in r[0]["later"]:
            out.append(f"    {key:20s}  follows B:  " + "   ".join(f"k={k} {q([x['later'][key][k][0] for x in r])}" for k in range(3)) + "     kept:  " + "   ".join(f"{q([x['later'][key][k][1] for x in r])}" for k in (1, 2)))
txt = "\n".join(out); print(txt); (HERE / "o21_summary.txt").write_text(txt + "\n", encoding="utf-8")
