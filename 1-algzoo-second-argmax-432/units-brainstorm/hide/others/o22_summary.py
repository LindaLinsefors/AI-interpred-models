"""Runner, 2026-12-30. Summary of o22_turn.json: the pointer (two numbers, found by the search) has its own linear map per low input; is it a rotation?   Output: o22_summary.txt"""
import json

import numpy as np

from nets import HERE

R = [r for r in json.loads((HERE / "o22_turn.json").read_text(encoding="utf-8")) if "error" not in r and r["turn"]]; q = lambda v: f"{np.median(v):.2f} [{np.quantile(v, .1):.2f}, {np.quantile(v, .9):.2f}]"; rot = lambda x: .01 < abs(x["turn"]["ang"][0]) < 179.99; out = ["the pointer's own linear map per low input"]
for nm, f in (("ours", lambda r: r["net"] == 0), ("68 others", lambda r: r["net"]), ("  others with then >= 0.95", lambda r: r["net"] and r["ex_then"] >= .95)):
    r = [x for x in R if f(x)]; p = [x for x in r if rot(x)]; out.append(f"{nm} (n {len(r)}): variance left by a linear map {q([x['turn']['left'] for x in r])};  a rotation (complex pair) in {len(p) / len(r):.2f};  angle per step {q([abs(x['turn']['ang'][0]) for x in p])};  factor per step {q([x['turn']['mod'][0] for x in p])}")
a = np.array(sorted(abs(x["turn"]["ang"][0]) for x in R if x["net"] and rot(x))); out.append("angles of the others: " + " ".join(f"{v:.0f}" for v in a)); out.append("histogram 0-20-...-180: " + str(np.histogram(a, np.arange(0, 181, 20))[0].tolist()))
out.append("not a rotation: " + "; ".join(f"net {x['net']} ({x['acc']:.3f}, then {x['ex_then']:.2f}): " + ", ".join(f"{m:.2f}@{g:.0f}" for m, g in zip(x["turn"]["mod"], x["turn"]["ang"])) for x in R if x["net"] and not rot(x)))
txt = "\n".join(out); print(txt); (HERE / "o22_summary.txt").write_text(txt + "\n", encoding="utf-8")
