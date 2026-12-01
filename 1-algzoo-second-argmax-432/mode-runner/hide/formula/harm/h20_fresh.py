"""cand_harm formulas on the lead's second test set (seed 5, bench_normal_seed5.npz, read only) and on the bench, scored as in
eval_candidates.row: lack of fit (all | new max | new runner-up | after | before), variance left, and variance left for
y / M_(t-1) on states with S_t > 0.2."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from cand_harm import FORMULAS                       # noqa: E402
from fdata import CONFIGS, VAR_Y, bench, lack        # noqa: E402

benches = {"bench (seed 2)": bench(), "fresh (seed 5)": dict(np.load(HERE / "bench_normal_seed5.npz"))}
for name, (k, f) in FORMULAS.items():
    print(f"{name} ({k} parameters)")
    for bn, b in benches.items():
        q = {kk: b[kk] for kk in ("Mp", "S", "aMp", "aS")}
        L = lack(np.asarray(f(q), float), b)
        pos = b["S"] > 0.2
        ratio = ((b["v_ages"][pos] + L[pos]) / b["Mp"][pos] ** 2).mean() / (b["y"][pos] / b["Mp"][pos]).var()
        cells = " | ".join(f"{L[c(b)].mean():.3f}" for c in CONFIGS.values())
        print(f"   {bn}: lack {L.mean():.4f} ({L.std() / np.sqrt(len(L)):.4f}) | {cells};  left {(b['v_ages'].mean() + L.mean()) / VAR_Y['normal']:.2%};  ratio {ratio:.2%}")
for bn, b in benches.items():
    pos = b["S"] > 0.2
    print(f"{bn}: best possible {b['v_ages'].mean() / VAR_Y['normal']:.2%}; ratio {(b['v_ages'][pos] / b['Mp'][pos] ** 2).mean() / (b['y'][pos] / b['Mp'][pos]).var():.2%}")
