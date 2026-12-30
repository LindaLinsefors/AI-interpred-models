"""Runner, 2026-12-30. Recount of o19_cuts.json after Lyra's remark (17:36): the pass rule of o19_summary.py left out one wrong-part effect, the POINTER deciding which input is named now
when the runner-up has moved (ru_now_p).   Output: o19_recount.txt"""
import json

import numpy as np

from nets import HERE

R = [r for r in json.loads((HERE / "o19_cuts.json").read_text(encoding="utf-8")) if r["net"] and r["demand"] == 0]; out = []
for d in (2, 3, 4):
    r = [x for x in R if x["dp"] == d]; own = np.array([min(x["ex_now"], x["ex_then"], x["ru_now"], x["new"], x["xmax"]) >= .9 for x in r]); old = np.array([max(x["ex_now_o"], x["ex_then_o"], x["new_o"], x["xmax_o"]) < .1 for x in r]); p = np.array([x["ru_now_p"] for x in r])
    out.append(f"pointer {d}: {len(r)} networks;  pass as counted {np.sum(own & old)} ({np.mean(own & old):.2f});  with the missing check {np.sum(own & old & (p < .1))} ({np.mean(own & old & (p < .1)):.2f});  the pointer's share of that job: median {np.median(p):.3f}, largest {p.max():.3f}")
txt = "\n".join(out); print(txt); (HERE / "o19_recount.txt").write_text(txt + "\n", encoding="utf-8")
