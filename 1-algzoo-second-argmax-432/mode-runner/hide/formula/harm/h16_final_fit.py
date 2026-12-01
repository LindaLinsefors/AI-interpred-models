"""Final fit of the nested formulas H5, H7, H11, H14 (fit set, seeds 3, 13, 23, 33), their constants for cand_harm.py,
validation numbers, a check of the decay (fitted against the runner eigenvalue 0.9735), and the ladder from values only.

All terms carry D = 0.9735^(m-2) for m >= 2 (m = min(aS, aMp) off the diagonal, 0 on it).  w = 42.75 deg.
"""
import numpy as np

from hlib import E1_, FIT_SEEDS, GROUPS, J_, VAL_SEEDS, Y_, aMp, by_conf, diag, e, formula, m, stats

fit, val = stats(FIT_SEEDS), stats(VAL_SEEDS)
W = np.radians(42.75)
nd = ~diag & (aMp > 0)
after = (GROUPS["after m=0"] | GROUPS["after m=1"] | GROUPS["after m>=2"]) * 1.0
before = (GROUPS["before m=1"] | GROUPS["before m>=2"]) * 1.0
young, m2 = (nd & (m <= 1)) * 1.0, (nd & (m >= 2)) * 1.0
K = lambda arr: (lambda s: arr * np.ones(100))
cw, sw, s2w = np.cos(W * e), np.sin(W * e), np.sin(2 * W * e)
TERMS = {   # name: (where, cell function); 'S' = S+ (Mp+ on the diagonal), 'So' = S+ off it, 'Mo' = Mp+ off it
    "a   Mp+ N": ("Mo", K(1)), "a_J Mp+ N J": ("Mo", K(J_)), "b   S+": ("S", K(1)), "b_Y S+ Y": ("So", K(Y_)),
    "s   S+ sin": ("S", K(sw)), "c   S+ cos": ("S", K(cw)), "a_E Mp+ N E1": ("Mo", K(E1_)),
    "b_B S+ [aS>aMp]": ("So", K(before)), "c_2 S+ cos [m>=2]": ("So", K(cw * m2)), "s_A S+ sin [aS<aMp]": ("So", K(sw * after)),
    "b_E S+ E1 [m<=1]": ("So", K(E1_ * young)),
    "s2Y S+ sin2 Y": ("So", K(s2w * Y_)), "c_A Mp+ cos [aS<aMp]": ("Mo", K(cw * after)), "b_E' S+ E1 N": ("So", K(E1_ * 1.0)),
}
ORDER = list(TERMS)
FAM = {"H5": ORDER[:5], "H7": ORDER[:7], "H11": ORDER[:11], "H14": ORDER[:14]}
np.set_printoptions(precision=4, suppress=True)
for name, keys in FAM.items():
    mod = formula(name, [TERMS[k] for k in keys]).fit(fit)
    print(f"\n{name}: {mod.npar} parameters, validation left {mod.left(val):.4%}")
    for k, t in zip(keys, mod.th):
        print(f"   {k:24s} {t:+.4f}")
    print("   by configuration (validation):", {k: f"{v:.4%}" for k, v in by_conf(mod.A, mod.B, val).items()})
    for lab, dec in (("rho fitted, shared", "one"), ("rho_M, rho_S fitted", "two")):
        def design(s, keys=keys, dec=dec):
            D = np.where(m >= 2, s[0] ** (m - 2.0), 1.0)
            DM = np.where(m >= 2, s[-1] ** (m - 2.0), 1.0) if dec == "two" else D
            mm = formula("", [TERMS[k] for k in keys], decay=np.ones(100)).design(())
            return mm[0] * DM[:, None], mm[1] * D[:, None]
        from hlib import Model
        mm = Model(lab, design, (0.9735,) if dec == "one" else (0.9735, 0.9735)).fit(fit)
        print(f"   check: {lab:22s} validation left {mm.left(val):.4%}  rho {np.round(mm.shape, 4)}  (S first)")

print("\nladder (values only first, then the age terms one at a time; decay D in all but the first two rows)")
from hlib import blocks, lin_fit, mse, VAR_Y   # noqa: E402
FA = np.column_stack([nd, diag, np.zeros(100)]).astype(float); FB = np.column_stack([np.zeros(100), np.zeros(100), nd]).astype(float)
th = lin_fit(FA, FB, fit)
print(f"   values only, a Mp+ N + b S+ N + c Mp+ (1 - N), no decay   3 par  validation left {mse(FA @ th, FB @ th, val) / VAR_Y:.4%}")
steps = [["a   Mp+ N", "b   S+"]]
for k in ("s   S+ sin", "b_Y S+ Y", "a_J Mp+ N J", "c   S+ cos", "a_E Mp+ N E1"):
    steps.append(steps[-1] + [k])
from hlib import Model as _M   # noqa: E402
nodec = formula("", [TERMS[k] for k in steps[0]], decay=np.ones(100)).fit(fit)
print(f"   a Mp+ N + b S+, no decay                                   2 par  validation left {nodec.left(val):.4%}")
for keys in steps:
    mod = formula("", [TERMS[k] for k in keys]).fit(fit)
    print(f"   + {keys[-1]:22s} (with D)                          {mod.npar:2d} par  validation left {mod.left(val):.4%}")
