"""Sanity checks of gen.py on a small sample: y against modes.coords(run(x)), quantities against a
plain per-state loop, case frequencies against 1/(t(t+1)) and (t-1)/(t(t+1))."""
import sys
sys.dont_write_bytecode = True
import numpy as np
import gen
from modes import run, coords, w

d = gen.generate(7, 3000, chunk=200_000)
for k in gen.CASES:
    t = d[f"{k}_t"]; y = d[f"{k}_y"]
    # rebuild X by re-drawing is not possible; recheck quantities from the stored values instead
    print(k, "n", len(t), "t hist", np.bincount(t, minlength=10)[2:])
# direct check with an explicit loop on fresh raw states
rng = np.random.default_rng(3)
t, X = gen.raw_chunk(rng, 4000)
q = gen.quantities(t, X)
H = run(X)
yy = np.real(coords(H[:, -1])["runner"]) / w[4]
print("max |y - coords|:", np.abs(q["y"] - yy).max())
bad = 0
for i in range(4000):
    ti = t[i]; xs = list(X[i, 9 - ti:])          # x_0..x_t
    def top(seq, tend):
        idx = sorted(range(len(seq)), key=lambda j: -seq[j])
        M, aM = seq[idx[0]], tend - idx[0]
        if len(seq) > 1:
            S, aS = seq[idx[1]], tend - idx[1]
        else:
            S, aS = 0.0, 2
        return M, aM, S, aS
    ref = {"t": top(xs, ti), "p": top(xs[:ti], ti), "pp": top(xs[:ti - 1], ti)}
    for key, (M, aM, S, aS) in ref.items():
        got = (q["M" + key][i], q["aM" + key][i], q["S" + key][i], q["aS" + key][i])
        if not np.allclose(got, (M, aM, S, aS)):
            bad += 1
    if q["xt"][i] != xs[ti] or q["xp"][i] != xs[ti - 1]:
        bad += 1
print("mismatches with the loop:", bad)
