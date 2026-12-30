"""Runner, 2026-12-30. Summary of o20_modes.json: do the four parts line up with groups of modes in the other networks?   Output: o20_summary.txt"""
import json

import numpy as np

from nets import HERE

R = json.loads((HERE / "o20_modes.json").read_text(encoding="utf-8")); R = [r for r in R if "error" not in r]; ours, oth = [r for r in R if r["net"] == 0], [r for r in R if r["net"]]; PART = ["values", "pointer", "list", "newest"]; J = ["max's value", "exchanged: then", "exchanged: now", "runner-up moved: now", "newest"]; q = lambda v: f"{np.median(v):.2f} [{np.quantile(v, .1):.2f}, {np.quantile(v, .9):.2f}]"; out = []
show = lambda r: "; ".join(f"{PART[g]}: " + ", ".join(f"{m}@{abs(a):.0f}" for gg, z, m, a in r["modes"] if gg == g) for g in range(4))
out += ["ours: score %.2f, passes %s, jobs %s" % (ours[0]["score"], ours[0]["ok"], ours[0]["own"]), "   " + show(ours[0]), ""]
out.append(f"{'networks':14s}  n    all jobs pass   score (modes)          score (random directions)   random passes   |  " + "   ".join(J))
for nm, f in (("all others", lambda r: True), (">= 0.95", lambda r: r["acc"] >= .95), ("0.93-0.95", lambda r: .93 <= r["acc"] < .95), ("0.90-0.93", lambda r: r["acc"] < .93)):
    r = [x for x in oth if f(x)]; c = [max(z[0] for z in x["ctrl"]) for x in r]; out.append(f"{nm:14s} {len(r):3d}      {np.mean([x['ok'] for x in r]):.2f}        {q([x['score'] for x in r])}     {q(c)}          {np.mean([any(z[1] for z in x['ctrl']) for x in r]):.2f}        |  " + "   ".join(q([x["own"][i] for x in r]) for i in range(5)))
out += ["", "job by job, share of the other networks in which it passes with modes (own >= 0.9, wrong parts < 0.1): " + ", ".join(f"{n} {np.mean([x['own'][i] >= .9 and x['own'][i] < 1.15 and x['oth'][i] < .1 for x in oth]):.2f}" for i, n in enumerate(J))]
P2 = [[(z, m, a) for g, z, m, a in r["modes"] if g == 1] for r in oth]; good = [i for i, r in enumerate(oth) if r["own"][1] >= .9]
out.append(f"pointer made of: one complex pair {np.mean([len(p) == 1 and p[0][0] == 2 for p in P2]):.2f}, one real mode {np.mean([len(p) == 1 and p[0][0] == 1 for p in P2]):.2f}, two or more modes {np.mean([len(p) > 1 for p in P2]):.2f}, none {np.mean([len(p) == 0 for p in P2]):.2f};  numbers in the pointer, median {np.median([sum(z for z, _, _ in p) for p in P2]):.0f}")
one = [p[0] for p in P2 if len(p) == 1 and p[0][0] == 2]; out.append(f"   single pairs: angle per step " + q([abs(a) for _, _, a in one]) + ", decay per step " + q([m for _, m, _ in one]) + f";  is it the slowest pair of the network: {np.mean([p[0][1] >= max([m for g, z, m, a in r['modes'] if z == 2]) - 1e-9 for p, r in zip(P2, oth) if len(p) == 1 and p[0][0] == 2]):.2f}")
out += ["", "the ten best: "] + [f"   {r['net']:4d} ({r['acc']:.3f}) score {r['score']:.2f} {'pass' if r['ok'] else '    '} jobs {r['own']}   {show(r)}" for r in sorted(oth, key=lambda r: -r["acc"])[:10]]
txt = "\n".join(out); print(txt); (HERE / "o20_summary.txt").write_text(txt + "\n", encoding="utf-8")
