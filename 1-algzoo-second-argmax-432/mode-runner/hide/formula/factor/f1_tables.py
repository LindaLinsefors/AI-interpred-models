"""Step 1: base formulas in Mp, S alone, and the free per-cell coefficients arranged by (configuration, e, m).

Fit on seed 3, validate on seed 4 (natural states: MSE / Var(y)); bench (seed 2) only for the reference rows.
Run:  python -B f1_tables.py > f1_tables.txt
"""
import time

import numpy as np

from common_f import P, VAR, bench, bench_left, load, left_nat

t0 = time.time()
d3, d4 = load()
b = bench()
print(f"loaded in {time.time() - t0:.0f} s; fit {len(d3['y']):,}, validation {len(d4['y']):,}, bench {len(b['y']):,}")
print(f"best possible on bench (four quantities): {b['v_ages'].mean() / VAR:.2%}")


def lsq(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


# ---- base formulas in the values only
eqf = lambda q: q["aS"] == q["aMp"]
for name, cols in (("a Mp+ + b S+ (S<Mp); c Mp+ (S=Mp)", lambda q: [P(q["Mp"]), P(q["S"])]),
                   ("+ negative parts and constant", lambda q: [P(q["Mp"]), P(q["S"]), np.minimum(q["Mp"], 0), np.minimum(q["S"], 0), np.ones(len(q["S"]))])):
    preds = {}
    for key, q in (("val", d4), ("bench", b)):
        preds[key] = np.zeros(len(q["y"]))
    coefs = {}
    for piece in (True, False):
        g = eqf(d3) == piece
        X = np.column_stack(cols(d3))[g]
        if piece:
            X = X[:, [0] + list(range(2, X.shape[1]))] if X.shape[1] > 2 else X[:, :1]
        c = lsq(X, d3["y"][g])
        coefs[piece] = c
        for key, q in (("val", d4), ("bench", b)):
            gq = eqf(q) == piece
            Xq = np.column_stack(cols(q))[gq]
            if piece:
                Xq = Xq[:, [0] + list(range(2, Xq.shape[1]))] if Xq.shape[1] > 2 else Xq[:, :1]
            preds[key][gq] = Xq @ c
    print(f"\n{name}:  S<Mp {np.round(coefs[False], 4)},  S=Mp {np.round(coefs[True], 4)}")
    print(f"   validation MSE/Var {left_nat(preds['val'], d4):.4%},  bench left {bench_left(preds['bench'], b):.4%}")

# ---- free cells (aMp, aS): y = A Mp+ + B S+ (diag: A Mp+)
np.set_printoptions(precision=2, suppress=True, linewidth=220)
A = np.full((10, 10), np.nan); B = A.copy(); N = np.zeros((10, 10), int)
pv, pb = np.zeros(len(d4["y"])), np.zeros(len(b["y"]))
for am in range(1, 10):
    for a_s in range(0, 10):
        g = (d3["aMp"] == am) & (d3["aS"] == a_s)
        N[am, a_s] = g.sum()
        if g.sum() < 50:
            continue
        cols = [P(d3["Mp"][g])] + ([] if am == a_s else [P(d3["S"][g])])
        c = lsq(np.column_stack(cols), d3["y"][g])
        A[am, a_s] = c[0]; B[am, a_s] = c[1] if am != a_s else np.nan
        for q, p in ((d4, pv), (b, pb)):
            gq = (q["aMp"] == am) & (q["aS"] == a_s)
            p[gq] = c[0] * P(q["Mp"][gq]) + (0 if am == a_s else c[1] * P(q["S"][gq]))
print(f"\nfree cells: validation MSE/Var {left_nat(pv, d4):.4%},  bench left {bench_left(pb, b):.4%}")

print("\n=== tables by configuration; rows e (age of the maximum at the event), columns m (steps since the event) ===")
for conf in ("after", "before"):
    for name, T in (("A (coef of Mp+)", A), ("B (coef of S+)", B)):
        tab = np.full((10, 10), np.nan)
        for am in range(1, 10):
            for a_s in range(0, 10):
                if conf == "after" and a_s < am:
                    tab[am - a_s, a_s] = T[am, a_s]
                if conf == "before" and a_s > am:
                    tab[a_s - am, am] = T[am, a_s]
        print(f"\n{conf}: {name}; rows e = 1..9, columns m = 0..8")
        for e in range(1, 10):
            print(f"  e={e}: " + " ".join("   .  " if np.isnan(v) else f"{v:6.2f}" for v in tab[e, :9]))
print("\ndiag: A (coef of Mp+) by e = aMp = 1..9")
print("  " + " ".join(f"{A[e, e]:6.2f}" for e in range(1, 10)))
print("\ncounts N[aMp, aS] (fit set)")
print(N[1:])
np.savez(r"C:\Users\linda\AppData\Local\Temp\claude\0c13cd028550ec56\23e260f3-210f-464f-9496-0871fee90061\scratchpad\cells_seed3.npz", A=A, B=B, N=N)
print(f"\ntotal {time.time() - t0:.0f} s")
