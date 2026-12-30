"""Runner, 2026-12-30.  Summary of train_on.py: does training widen a narrow spread?   Per learning rate and start (4 runs each): accuracy on normal inputs, spread (half range of the comparators' thresholds, leads), largest read weight, during the run;
at the end also the accuracy with 0.3% random errors in every weight.   Output: train_on_summary.txt"""
import numpy as np

from nets import HERE
from spread_lib import accuracy, measure

SHOW = [0, 1, 5, 20, 60, 130, 200]; out = []; md = lambda v: np.nanmedian(v) if np.isfinite(v).any() else np.nan
for f in sorted(HERE.glob("train_on_0*.npz"), key=lambda f: -float(f.stem.split("_")[-1])) + sorted(HERE.glob("train_on_5e-05.npz")):
    d = np.load(f); lr = float(f.stem.split("_")[-1]); ns = int(d["seeds"]); ep = list(d["epochs"]); out += ["", f"learning rate {lr:g} at the start", f"{'start':14s} {'epoch':>12s} " + " ".join(f"{e:6d}" for e in SHOW) + "    end: best run, accuracy with 0.3% errors"]
    for i, nm in enumerate(d["names"]):
        r = range(i * ns, (i + 1) * ns); m = {e: [measure(*(d[k][ep.index(e), j].astype(float) for k in ("w", "W", "U"))) for j in r] for e in SHOW}; a = {e: d["acc"][ep.index(e), 0, list(r)] for e in SHOW}; e = SHOW[-1]; b = max(r, key=lambda j: d["acc"][ep.index(e), 0, j]); q = [d[k][ep.index(e), b].astype(float) for k in ("w", "W", "U")]
        out.append(f"{str(nm):14s} {'accuracy':>12s} " + " ".join(f"{np.median(a[x]):6.3f}" for x in SHOW) + f"    {d['acc'][ep.index(e), 0, b]:.4f}, {accuracy(*q, eps=.003, draws=4):.3f}")
        out.append(f"{'':14s} {'spread':>12s} " + " ".join(f"{md(np.array([z['half'] for z in m[x]])):6.2f}" for x in SHOW)); out.append(f"{'':14s} {'read weight':>12s} " + " ".join(f"{md(np.array([z['G'] for z in m[x]])):6.1f}" for x in SHOW) + f"    comparators {', '.join(str(z['n']) for z in m[e])}")
txt = "\n".join(out); print(txt); (HERE / "train_on_summary.txt").write_text(txt + "\n", encoding="utf-8")
