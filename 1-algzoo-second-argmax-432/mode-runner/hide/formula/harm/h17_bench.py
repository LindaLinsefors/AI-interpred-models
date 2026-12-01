"""Final numbers: the formulas of cand_harm.py on the bench (seed 2), by configuration (fdata.report), after a check that
cand_harm reproduces the fitted formulas of h16 on validation states (largest difference printed)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cand_harm import FORMULAS        # noqa: E402
from fdata import VAR_Y, bench, data, lack, report   # noqa: E402

sys.argv = [sys.argv[0]]
ns = {}
exec(open(Path(__file__).with_name("h16_final_fit.py"), encoding="utf-8").read().split("np.set_printoptions")[0], ns)
d = data(500_000, 4)
for (name, (k, f)), (hname, keys) in zip(FORMULAS.items(), ns["FAM"].items()):
    mod = ns["formula"](hname, [ns["TERMS"][kk] for kk in keys]).fit(ns["fit"])
    assert mod.npar == k
    print(f"{name}: largest |cand_harm - fitted| on 500,000 validation states = {np.abs(f(d) - mod.predict(d)).max():.2e}")

b = bench()
print(f"\nbench: best possible {b['v_ages'].mean() / VAR_Y['normal']:.4%}")
for name, (k, f) in FORMULAS.items():
    L = report(f(b), b, f"{name}: {k} parameters")
    print(f"  => variance left {(b['v_ages'].mean() + L) / VAR_Y['normal']:.4%}  (lack of fit {L:.4f})")
