"""Score every candidate formula (cand_*.py: FORMULAS = {name: (number of parameters, predict)}) on the test
states of fdata.bench() (seed 2) and on a second set that no search used (seed 5, built here, cached in
bench_normal_seed5.npz).  Lack of fit and variance left as in fdata.report.

Run:  python -B eval_candidates.py > eval_candidates.txt
"""
import importlib
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fdata import CONFIGS, KEEP, PAIR, VAR_Y, bench, groups, lack, resample, states, y_final   # noqa: E402


def bench2(n=200_000, K=32, seed=5):
    path = HERE / "bench_normal_seed5.npz"
    if path.exists():
        return dict(np.load(path))
    rng = np.random.default_rng(seed)
    s = states(rng, n, "normal")
    out = dict(y=y_final(s["X"]), K=K, **{k: s[k] for k in KEEP})
    out["m_ages"], out["v_ages"], *_ = groups(rng, s, K, lambda r, sb: resample(r, sb, K, PAIR, "normal", False), ("Mp", "S", "aMp", "aS"))
    np.savez_compressed(path, **out)
    return out


def row(f, b):
    L = lack(f, b)
    cells = [L.mean()] + [L[c(b)].mean() for c in CONFIGS.values()]
    left = (b["v_ages"].mean() + L.mean()) / VAR_Y["normal"]
    pos = b["S"] > 0.2                                 # scale-free: y / M_(t-1) on the states with S_t > 0.2 (M_(t-1) >= 0.2)
    left_ratio = ((b["v_ages"][pos] + L[pos]) / b["Mp"][pos] ** 2).mean() / (b["y"][pos] / b["Mp"][pos]).var()
    return left, cells, L.std() / np.sqrt(len(L)), left_ratio


if __name__ == "__main__":
    benches = {"bench (seed 2)": bench(), "fresh (seed 5)": bench2()}
    for name, b in benches.items():
        pos = b["S"] > 0.2
        print(f"{name}: best possible variance left {b['v_ages'].mean() / VAR_Y['normal']:.2%}; for y / M_(t-1) on S_t > 0.2: "
              f"{(b['v_ages'][pos] / b['Mp'][pos] ** 2).mean() / (b['y'][pos] / b['Mp'][pos]).var():.2%}")
    print("\nlack of fit: all states (s.e.) | new maximum | new runner-up | runner-up after | runner-up before;  variance left;  same for y / M_(t-1), S_t > 0.2")
    for path in sorted(HERE.glob("cand_*.py")):
        mod = importlib.import_module(path.stem)
        for fname, (npar, predict) in mod.FORMULAS.items():
            print(f"\n{path.stem} / {fname}  ({npar} parameters)")
            for bname, b in benches.items():
                q = {k: b[k] for k in ("Mp", "S", "aMp", "aS")}
                left, cells, se, left_ratio = row(np.asarray(predict(q), float), b)
                print(f"   {bname}: {cells[0]:.4f} ({se:.4f}) | " + " | ".join(f"{c:.3f}" for c in cells[1:]) + f";  left {left:.2%};  ratio {left_ratio:.2%}")
