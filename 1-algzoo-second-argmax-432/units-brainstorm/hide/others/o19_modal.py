"""Runner, 2026-12-30. Runs cutlib.fit on Modal, one container per fit.   modal run o19_modal.py  -> o19_cuts.json (summary: o19_summary.py)"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent; app = modal.App("runner-cuts")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy").pip_install("torch", index_url="https://download.pytorch.org/whl/cpu").add_local_file(HERE / "cutlib.py", "/root/cutlib.py").add_local_file(HERE / "nets.npz", "/root/nets.npz")


@app.function(image=image, cpu=2, memory=4096, timeout=900)
def one(j, dp, demand, seed):
    import sys

    import numpy as np
    import torch
    sys.path.insert(0, "/root"); torch.set_num_threads(2); import cutlib
    P = dict(np.load("/root/nets.npz")); return cutlib.fit(P, j, dp, demand, seed)


@app.local_entrypoint()
def main(small: int = 0, control: int = 0):
    import numpy as np
    D = np.load(HERE / "o6_holders.npz"); keep, acc = D["keep"], D["acc"]; rng = np.random.default_rng(0); top = [int(j) for j in keep[(acc >= .95) & (keep > 1)]]; mid = [int(j) for j in rng.permutation(keep[(acc >= .93) & (acc < .95) & (keep > 1)])[:20]]; low = [int(j) for j in rng.permutation(keep[(acc >= .90) & (acc < .93) & (keep > 1)])[:20]]
    jobs = [(j, d, q, 7) for j in [0] + top + mid + low for d, q in ((2, 0), (3, 0), (4, 0), (4, 1), (6, 1))] + [(0, d, q, 8) for d, q in ((2, 0), (3, 0), (4, 0), (4, 1), (6, 1))]
    if control:                                                          # one-number pointer; jobs swapped with 2 and 4 numbers for 'now'
        jobs = [(j, d, q, 7) for j in [0] + top + mid + low for d, q in ((1, 0), (2, 2), (4, 2))]
    jobs = jobs[:3] if small else jobs; res = []
    for r in one.starmap(jobs, return_exceptions=True, order_outputs=False):
        res.append(r if isinstance(r, dict) else {"error": repr(r)[:300]})
        if len(res) % 25 == 0 or small:
            print(len(res), "of", len(jobs), res[-1], flush=True)
    (HERE / ("o19_small.json" if small else "o19_control.json" if control else "o19_cuts.json")).write_text(json.dumps(res), encoding="utf-8"); print("done", len(res), "errors", sum("error" in r for r in res))
