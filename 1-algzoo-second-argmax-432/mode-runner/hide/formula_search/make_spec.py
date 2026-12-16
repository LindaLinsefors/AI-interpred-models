"""Build the deduplicated candidate set of every case on pilot rows (seed 100) and save it as spec.json.
Run:  python -B make_spec.py [pos] > make_spec[_pos].txt   (pos: only states with S_t > 0, saved as spec_pos.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fs_common import CASES, build_spec, natural, quantities   # noqa: E402

if __name__ == "__main__":
    X, t = natural(np.random.default_rng(100), 400_000)
    q = quantities(X, t)
    pos = sys.argv[1:] == ["pos"]
    specs = {}
    for c, name in enumerate(CASES):
        m = (q["case"] == c) & ((q["S"] > 0) if pos else True)
        qc = {k: v[m][:40_000] for k, v in q.items()}
        spec = build_spec(qc, c)
        specs[c] = spec
        ncol = sum(len(g["cols"]) for g in spec)
        print(f"case {name}: {m.mean():.4f} of states; {len(spec)} groups, {ncol} columns", flush=True)
        vals = sorted({(g['value'], g['sign']) for g in spec})
        print("   value parts:", vals)
    (HERE / ("spec_pos.json" if pos else "spec.json")).write_text(json.dumps(specs))
