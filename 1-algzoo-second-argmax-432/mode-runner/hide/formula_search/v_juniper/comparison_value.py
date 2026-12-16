"""Juniper, 2026-12-11: the value the network itself compares a new input with.

Main-case states at t <= 8 (S_t > 0).  Feed one more input x and read the answer.  x* = the smallest x (found by
bisection between S_prev+ - (S_t - S_prev+) and M_t) at which the answer names the new input.  A network that knew
the runner-up exactly would have x* = S_t.  Per kind of event and e:
  - share of states with a crossing in the bracket, and with x* inside the band (S_prev+, S_t) or above S_t;
  - median and quartiles of u* = (x* - S_prev+) / (S_t - S_prev+)   (1 = at S_t, 0 = at S_prev+);
  - least squares x* ~ a M_t + b S_t + c S_prev+ (no intercept), its R2, and the same for zeta_runner / w_4.
Output: comparison_value.txt.   Run: python -B comparison_value.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FS = HERE.parent
sys.path.insert(0, str(FS)); sys.path.insert(0, str(FS.parent)); sys.path.insert(0, str(FS.parents[2] / "mechanistic-report" / "hide"))
import fs_main as F                                                # noqa: E402
from fs_common import natural                                      # noqa: E402
from common import ORD, U, W, w                                    # noqa: E402
from modes import LEFT                                             # noqa: E402

l = np.real(LEFT["runner"]) / w[4]
HI = 0.5        # upper end of the bracket: this share of the way from S_t to M_t (very near M_t the network often names neither)
X, t = natural(np.random.default_rng(1214), 5_000_000)
q = F.quantities(X, t)
m = F.mask(q, "main") & (t <= 8)
X, q = X[m], {k: v[m] for k, v in q.items()}
n = len(X)
h = np.zeros((n, 16))
for c in range(10):
    h = np.maximum(X[:, c, None] * w + h @ W.T, 0)
hW = h @ W.T
sv = np.maximum(q["Sv"], 0); width = q["S"] - sv
names_new = lambda x: np.argmax(np.maximum(x[:, None] * w + hW, 0) @ U.T, 1) == 9
lo, hi = sv - width, q["S"] + HI * (q["M"] - q["S"])
ok = ~names_new(lo) & names_new(hi)
for _ in range(30):
    mid = (lo + hi) / 2
    nn = names_new(mid)
    hi = np.where(nn, mid, hi); lo = np.where(nn, lo, mid)
xs = hi
us = (xs - sv) / width
zeta = h[:, ORD] @ l
e = np.abs(q["aM"] - q["aS"]); nru = q["aS"] < q["aM"]
A = np.column_stack([q["M"], q["S"], sv])
out = [f"main-case states at t <= 8, S_t > 0: {n:,}; a crossing was bracketed in {ok.mean():.3f} of them", ""]
for kind, sel in (("new runner-up", nru), ("overtaking", ~nru)):
    out.append(f"-- {kind}: e | states | bracketed | u* quartiles (25, 50, 75%) | share with u* < 0.9, with u* > 1.1 |"
               " x* ~ a M_t + b S_t + c S_prev+: a, b, c, R2 | zeta/w_4 on the same: a, b, c")
    extra = [f"   {kind}, the deviation from S_t in terms of the two gaps:"]
    for ee in range(1, 7):
        k0 = sel & (e == ee); k = k0 & ok
        qs = np.quantile(us[k], [0.25, 0.5, 0.75])
        co = np.linalg.lstsq(A[k], xs[k], rcond=None)[0]
        r2 = 1 - ((xs[k] - A[k] @ co) ** 2).sum() / ((xs[k] - xs[k].mean()) ** 2).sum()
        cz = np.linalg.lstsq(A[k], zeta[k], rcond=None)[0]
        B = np.column_stack([width[k], q["M"][k] - q["S"][k]])
        cd = np.linalg.lstsq(B, xs[k] - q["S"][k], rcond=None)[0]
        r2d = 1 - ((xs[k] - q["S"][k] - B @ cd) ** 2).sum() / ((xs[k] - q["S"][k]) ** 2).sum()
        extra.append(f"e={ee}: x* - S_t = {cd[0]:+.3f} (S_t - S_prev+) {cd[1]:+.3f} (M_t - S_t), uncentred R2 {r2d:.2f};"
                     f" rms of (x* - S_t)/S_t = {np.sqrt(np.mean(((xs[k] - q['S'][k]) / q['S'][k]) ** 2)):.3f}")
        out.append(f"e={ee} | {k0.sum():>7,} | {k.sum() / k0.sum():.3f} | " + " ".join(f"{v:.2f}" for v in qs)
                   + f" | {(us[k] < 0.9).mean():.2f}, {(us[k] > 1.1).mean():.2f} | " + " ".join(f"{v:+.2f}" for v in co) + f", {r2:.3f} | "
                   + " ".join(f"{v:+.2f}" for v in cz))
    out += extra + [""]
(HERE / "comparison_value.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
