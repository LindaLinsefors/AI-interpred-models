"""Lead's front formulas for the main case, refit on my fit set (seed 41) and scored on my test set (seed 42)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vcommon import FIT, FS, TEST, fit_test, spec_columns  # noqa: E402

R = json.loads((FS / "results_case6.json").read_text())["k"]
print(f"main case: fit {int(FIT['N']):,} states, test {int(TEST['N']):,} states")
for k in range(1, 9):
    row = R[str(k)][0]
    F, V, _ = spec_columns(row["groups"])
    f, te, _ = fit_test(F, V)
    print(f"k={k}: lead fit {100*row['fit']:.4f} test2 {100*row['test2']:.4f} | mine fit {f:.4f} test {te:.4f}  groups {row['groups']}")
