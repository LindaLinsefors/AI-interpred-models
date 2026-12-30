"""Runner, 2026-12-30. The cuts of o19 again, followed for one and two more low inputs (cutlib_later.py).   modal run o21_modal.py -> o21_later.json"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent; app = modal.App("runner-later")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy").pip_install("torch", index_url="https://download.pytorch.org/whl/cpu").add_local_file(HERE / "cutlib_later.py", "/root/cutlib_later.py").add_local_file(HERE / "nets.npz", "/root/nets.npz")


@app.function(image=image, cpu=2, memory=4096, timeout=900)
def one(j, dp, demand, seed):
    import sys

    import numpy as np
    import torch
    sys.path.insert(0, "/root"); torch.set_num_threads(2); import cutlib_later
    P = dict(np.load("/root/nets.npz")); return cutlib_later.fit(P, j, dp, demand, seed, True)


@app.local_entrypoint()
def main(small: int = 0, control: int = 0):
    import numpy as np
    D = np.load(HERE / "o6_holders.npz"); keep, acc = D["keep"], D["acc"]; rng = np.random.default_rng(0); top = [int(j) for j in keep[(acc >= .95) & (keep > 1)]]; mid = [int(j) for j in rng.permutation(keep[(acc >= .93) & (acc < .95) & (keep > 1)])[:20]]; low = [int(j) for j in rng.permutation(keep[(acc >= .90) & (acc < .93) & (keep > 1)])[:20]]
    jobs = [(j, d, 0, 7) for j in [0] + top + mid + low for d in (2, 3)]
    jobs = jobs[:3] if small else jobs; res = []
    for r in one.starmap(jobs, return_exceptions=True, order_outputs=False):
        res.append(r if isinstance(r, dict) else {"error": repr(r)[:300]})
        if len(res) % 25 == 0 or small:
            print(len(res), "of", len(jobs), res[-1], flush=True)
    (HERE / ("o21_small.json" if small else "o21_later.json")).write_text(json.dumps(res), encoding="utf-8"); print("done", len(res), "errors", sum("error" in r for r in res))
