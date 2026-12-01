"""Free per-cell coefficients A(aMp, aS), B(aMp, aS) of y ~ A Mp+ + B S+ (seed 3, 4M states), re-indexed by
configuration, e (age of the maximum at the event that made the pair) and m (steps since that event).
Validation MSE (seed 4, 2M states) of the free cells and of the values-only model, as a share of Var(y)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import VAR_Y, AM, AS, cell_stats, configs, em, free, free_se, mse   # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
s3, s4 = cell_stats(4_000_000, 3), cell_stats(2_000_000, 4)
A, B = free(s3)
sA, sB = free_se(s3)
print(f"free cells (fit seed 3): validation MSE (seed 4) {mse(s4, A, B):.4f} = {mse(s4, A, B) / VAR_Y:.2%} of Var(y)")
C = configs()
e, m = em()

for name in ("diag", "after", "before"):
    g = C[name]
    print(f"\n== {name}: rows m, columns e = 1..9 ==")
    for lab, T, sT in (("A (Mp+)", A, sA), ("B (S+)", B, sB)):
        if name == "diag" and lab.startswith("B"):
            continue
        print(f"  {lab}")
        for mm in range(0, 9):
            row = [f"{T[g & (e == ee) & (m == mm)][0]:6.2f}" if (g & (e == ee) & (m == mm)).any() else "     ." for ee in range(1, 10)]
            if any(r.strip() != "." for r in row):
                print(f"   m={mm}: " + " ".join(row))
        print("   s.e. (m = 2, or m = 0 for diag): " + " ".join(f"{sT[g & (e == ee) & (m == (0 if name == 'diag' else 2))][0]:5.2f}"
                                                         if (g & (e == ee) & (m == (0 if name == 'diag' else 2))).any() else "    ." for ee in range(1, 10)))
print("\nshare of states by configuration (seed 3):", {k: round(float(s3["n"][g].sum() / s3["n"].sum()), 3) for k, g in C.items()})
print("share with aS = 0 / aS = 1 (after):", round(float(s3["n"][C["after"] & (AS == 0)].sum() / s3["n"].sum()), 3),
      round(float(s3["n"][C["after"] & (AS == 1)].sum() / s3["n"].sum()), 3), "  before with aMp = 1:",
      round(float(s3["n"][C["before"] & (AM == 1)].sum() / s3["n"].sum()), 3))

# values only: y = a Mp+ + b S+ off the diagonal, c Mp+ on it (3 parameters)
diag = AM == AS
num = lambda k, g: s3[k][g].sum()
G = np.array([[num("MM", ~diag), num("MS", ~diag)], [num("MS", ~diag), num("SS", ~diag)]])
ab = np.linalg.solve(G, [num("yM", ~diag), num("yS", ~diag)])
c = num("yM", diag) / num("MM", diag)
Av, Bv = np.where(diag, c, ab[0]), np.where(diag, 0, ab[1])
print(f"\nvalues only: {ab[0]:.3f} Mp+ + {ab[1]:.3f} S+, diagonal {c:.3f} Mp+: validation MSE {mse(s4, Av, Bv) / VAR_Y:.2%}")
for name, g in C.items():
    print(f"   {name:7s} share of MSE excess over free cells: "
          f"{(mse(s4, Av, Bv, g) - mse(s4, A, B, g)) * s4['n'][g].sum() / s4['n'].sum() / VAR_Y:.2%} points")
