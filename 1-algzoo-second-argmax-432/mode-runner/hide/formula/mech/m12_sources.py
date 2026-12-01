"""Where do the age effects come from?  Exact split of y by source, from the update rule of the runner coordinate:
    y(t) = sum_s lambda^(t-s) u(s),   u(s) = 0.101 x_s + (pulses of neurons 4, 5, 9 at s-1) + sum_{n in Pbar} l[n] [-h~_s[n]]_+ / w_4,
where the last sum holds the comparators that x_s switched off and the clipped wave neurons.  Each source is
regressed on Mp+, S+ cell by cell (2M states, seed 3); the per-source coefficients add up to the free cell fit.
Printed: the coefficient of S+ (B) by source at m = 2 for 'after' and 'before', and of Mp+ on the diagonal, by e;
and the steps of A and B at the pulse times."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parents[3] / "mechanistic-report" / "hide"))
from common import COMP, ORD, W, w                     # noqa: E402
from modes import LAM, LEFT                            # noqa: E402
from runner_pairs_ages import states                   # noqa: E402
from runner_given_four import y_final                  # noqa: E402

lam = float(np.real(LAM["runner"]))
l = np.real(LEFT["runner"])
w4 = w[4]
s = states(np.random.default_rng(3), 2_000_000, "normal")
X = s["X"]
n = len(X)
WAVE = [i for i in ORD if i not in COMP]
src = {k: np.zeros(n) for k in ("input", "n4", "n5", "n9", "comp 1", "comp 6", "comp 7", "comp 8", "wave clips")}
h = np.zeros((n, 16))
for c in range(10):
    z = X[:, c, None] * w + h @ W.T
    u = {"input": (l @ w[ORD]) * X[:, c], "n4": (l @ W[ORD, 4]) * h[:, 4], "n5": (l @ W[ORD, 5]) * h[:, 5], "n9": (l @ W[ORD, 9]) * h[:, 9]}
    clip = np.maximum(-z[:, ORD], 0) * l
    for j, nn in enumerate(ORD):
        key = f"comp {nn}" if nn in COMP else "wave clips"
        u[key] = u.get(key, 0) + clip[:, j]
    for k in src:
        src[k] = lam * src[k] + u[k] / w4
    h = np.maximum(z, 0)
total = sum(src.values())
y = y_final(X)
print(f"check: max |sum of sources - y| = {np.abs(total - y).max():.2e}")

P = lambda a: np.maximum(a, 0)
M, S = P(s["Mp"]), P(s["S"])
aM, aS = s["aMp"], s["aS"]
cell = aM * 10 + aS
G11, G12, G22 = (np.bincount(cell, v, 100) for v in (M * M, M * S, S * S))


def coef(v):
    """Per-cell least squares of v on (Mp+, S+); on the diagonal one coefficient on Mp+ (B = 0)."""
    r1, r2 = np.bincount(cell, v * M, 100), np.bincount(cell, v * S, 100)
    det = G11 * G22 - G12 ** 2
    with np.errstate(all="ignore"):
        A, B = (G22 * r1 - G12 * r2) / det, (G11 * r2 - G12 * r1) / det
        diag = np.arange(100) // 10 == np.arange(100) % 10
        A[diag], B[diag] = r1[diag] / G11[diag], 0
    return A.reshape(10, 10), B.reshape(10, 10)


tabs = {k: coef(v) for k, v in src.items()}
tabs["all"] = coef(y)
fmt = lambda row: " ".join(f"{x:6.2f}" for x in row)
print("\nB (coefficient of S+) by source, m = 2, by e = 1..7")
for conf, cellof in (("after", lambda e: (e + 2, 2)), ("before", lambda e: (2, e + 2))):
    print(f"  {conf}")
    for k, (A, B) in tabs.items():
        print(f"    {k:11s} " + fmt([B[cellof(e)] for e in range(1, 8)]))
print("\nA on the diagonal (x_t a new maximum, e = aMp = 1..9) by source")
for k, (A, B) in tabs.items():
    print(f"    {k:11s} " + fmt([A[e, e] for e in range(1, 10)]))
print("\nsteps at the pulse times, by source (mean over e = 1..6)")
steps = {"A: before, m = 2 minus lambda * (m = 1)": lambda A, B: [A[2, e + 2] - lam * A[1, e + 1] for e in range(1, 7)],
         "B: after, m = 2 minus lambda * (m = 1)": lambda A, B: [B[e + 2, 2] - lam * B[e + 1, 1] for e in range(1, 7)],
         "B: before e = 1 minus e = 2, m = 2": lambda A, B: [B[2, 3] - B[2, 4]],
         "B: after e = 1 minus e = 2, m = 2": lambda A, B: [B[3, 2] - B[4, 2]]}
for lab, fn in steps.items():
    print(f"  {lab}")
    print("    " + "  ".join(f"{k} {np.mean(fn(*AB)):+.2f}" for k, AB in tabs.items()))
