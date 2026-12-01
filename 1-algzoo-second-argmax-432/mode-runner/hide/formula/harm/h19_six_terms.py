"""Six-term check: H5 + one more term from the h16 list (validation), against the beam's six-term optimum (4.311%)."""
import numpy as np

exec(open(__file__.replace("h19_six_terms.py", "h16_final_fit.py"), encoding="utf-8").read().split("np.set_printoptions")[0])
for extra in ORDER[5:]:
    mod = formula("", [TERMS[k] for k in ORDER[:5] + [extra]]).fit(fit)
    print(f"H5 + {extra:24s} validation left {mod.left(val):.4%}")
