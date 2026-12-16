"""Refits of the classifier probes of linear-probes-positive on one part of the state alone,
and on all parts but one (parts: basis.py). One Modal container per fit; each regenerates
the same data (seed 0) and fits on 400k of the pooled training states.

Run:  modal run refits_modal.py        (writes refits.npz beside this script)
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CASE = HERE.parent.parent
WS = CASE.parent
R = "/ws"
FILES = [WS / "reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz",
         CASE / "mechanistic-report/hide/common.py", CASE / "mechanistic-report/hide/modes.py",
         CASE / "hide/linear-probes-positive/linear_probes.py",
         CASE / "hide/linear-probes-positive/update_probes.py", HERE / "basis.py"]
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy", "scikit-learn", "matplotlib").env({"PYTHONDONTWRITEBYTECODE": "1"})
for f in FILES:
    image = image.add_local_file(f, f"{R}/{f.relative_to(WS).as_posix()}")
app = modal.App("probe-modes-refits", image=image)

N_UPD = 7
PARTS = ["level", "runner", "clock", "h2", "alt", "h3", "short", "trans", "echo", "n4", "n5", "n9"]


@app.function(cpu=2, memory=8192, timeout=1200)
def fit(job):
    import sys
    sys.path.insert(0, f"{R}/1-algzoo-second-argmax-432/hide/probes-vs-modes")
    import basis
    return basis.refit(tuple(job))


@app.local_entrypoint()
def main():
    import numpy as np
    jobs = []
    for kind, n, parts in (("age", 6, PARTS), ("upd1", N_UPD, PARTS + ["x_t"]), ("upd2", N_UPD, PARTS)):
        for i in range(n):
            jobs.append((kind, i, "all", ""))
            jobs += [(kind, i, mode, p) for p in parts for mode in ("alone", "without")]
    res = list(fit.map(jobs, order_outputs=False))
    keys = np.array(["|".join(map(str, j)) for j, _ in res])
    np.savez(HERE / "refits.npz", keys=keys, acc=np.array([a for _, a in res]))
    print(f"{len(res)} fits saved to refits.npz")
