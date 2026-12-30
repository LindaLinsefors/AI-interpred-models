"""Runner, 2026-12-30. Numbers for section 4 of ../what_it_remembers.md: what switching the comparators off does to the pointer and the list.

(1) New maximum x (1.1 to 2 M), old top two at least 2 steps old.  z = the clock's complex coordinate, lambda = its eigenvalue.  How much of the old pointer is left directly after x
    has been read: Re[z' / (lambda z)] (1 = all, 0 = none).  Neuron 4's pulse reaches the clock only one step later.
(2) The old maximum's score minus the old runner-up's, in input units (/ 61.8), split into the four parts, before x (carried on with an input 0 instead) and after x.  Same for later steps.
(3) New runner-up x = S + u (M - S): how much of the pointer is left, by u;  prediction: 1 - u for a young maximum.
(4) The two copies: scores from the clock's part on the comparators and on the other neurons;  what is left of their sum.
Output: page_handover.txt"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

o = [n for n in range(16) if n not in (4, 5, 9)]; lam, V = np.linalg.eig(W[np.ix_(o, o)]); L = np.linalg.inv(V); Q = {}
for nm, r in {"values": (1.0099, .9735), "list": (.9370, .9283, .8373, .7350), "pointer": (.9509,), "newest": (.2310, .0010)}.items():
    g = [i for i in range(13) if min(abs(abs(lam[i]) - a) for a in r) < .003]; q = np.zeros((16, 16)); q[np.ix_(o, o)] = (V[:, g] @ L[g]).real; Q[nm] = q
Q["neurons 4, 5, 9"] = np.diag([1. if n in (4, 5, 9) else 0. for n in range(16)]); c = [i for i in range(13) if abs(abs(lam[i]) - .9509) < .003 and lam[i].imag > 0][0]; l, lc = L[c], lam[c]; Z = lambda h: h[:, o] @ l
N, t0 = 200_000, 7; X = sample(N, seed=2001)[:, :t0]; X = X[X.max(1) > .3]; X = X / X.max(1, keepdims=True); N = len(X); R = np.arange(N); step = lambda h, x: np.maximum(np.asarray(x).reshape(-1, 1) * w + h @ W.T, 0); h = np.zeros((N, 16))
for t in range(t0):
    h = step(h, X[:, t])
od = np.argsort(-X, 1); m, s = od[:, 0], od[:, 1]; S = X[R, s]; aM = t0 - 1 - m; k = (S > .2) & (np.maximum(m, s) <= t0 - 3) & (h[:, [4, 5, 9]].sum(1) < 1e-9); rng = np.random.default_rng(1); zero = np.zeros(N); out = [f"{k.sum():,} calm states after {t0} inputs, S > 0.2 M, M = 1"]
x = 1.1 + .9 * rng.random(N); g = step(h, x); left = (Z(g) / (lc * Z(h))).real; out += ["", "(1) share of the old pointer left directly after a new maximum: median %.2f [10%%, 90%%: %.2f, %.2f];  by the maximum's age before x, 2..6: " % (np.median(left[k]), np.quantile(left[k], .1), np.quantile(left[k], .9)) + " ".join(f"{np.median(left[k & (aM == a)]):.2f}" for a in range(2, 7)) + f";  all four comparators off in {np.mean((g[k][:, [1, 6, 7, 8]] < 1e-9).all(1)):.2f}"]


def split(h, n):                                                         # (score of the old maximum - score of the old runner-up) / 61.8 after n inputs, by part
    d = (U[10 - n + m] - U[10 - n + s]) / 61.8; return {q: np.mean(np.einsum("ij,ij->i", d, h @ P.T)[k]) for q, P in Q.items()}


out.append("\n(2) old maximum minus old runner-up, input units, mean over states (mean lead %.2f)        " % (1 - S)[k].mean() + "".join(f"{q:>17s}" for q in Q) + "            sum")
for nm, a in (("before x", [h]), ("one input 0 instead of x", [step(h, zero)]), ("x read", [g]), ("x and one input 0", [step(g, zero)]), ("x and two inputs 0", [step(step(g, zero), zero)]), ("two more inputs 0 without x", [step(step(step(h, zero), zero), zero)])):
    n = {"before x": 7, "one input 0 instead of x": 8, "x read": 8, "x and one input 0": 9}.get(nm, 10); v = split(a[0], n); out.append(f"    {nm:86s}" + "".join(f"{z:+17.2f}" for z in v.values()) + f"{sum(v.values()):+15.2f}")
out.append("\n(3) new runner-up at S + u (M - S): share of the pointer left directly after it (median), by u")
ages = ((2, 3), (4, 4), (5, 6)); out.append("    maximum's age before x:  " + "   ".join(f"u = {u:.1f}" for u in np.arange(.1, 1, .2)) + "   1.0")
for lo, hi in ages:
    row = []
    for u in (.1, .3, .5, .7, .9, 1.):
        g3 = step(h, S + u * (1 - S)); row.append(np.median((Z(g3) / (lc * Z(h))).real[k & (aM >= lo) & (aM <= hi) & (S < .9)]))
    out.append(f"    {lo} to {hi}:                   " + "      ".join(f"{v:.2f}" for v in row))
P = h @ Q["pointer"].T; C = [1, 6, 7, 8]; O = [n for n in range(16) if n not in C]; a, b = P[:, C] @ U[:, C].T, P[:, O] @ U[:, O].T; rm = lambda v: np.sqrt(np.mean(v[k] ** 2)) / 61.8
out.append(f"\n(4) scores from the clock's part, root mean square over places, input units: from the comparators {rm(a):.3f}, from the other neurons {rm(b):.3f}, sum {rm(a + b):.3f}")
out.append(f"    the clock's length |z| / w4 against M - r_max (what is missing of the maximum), M - S: correlation " + ", ".join(f"{np.corrcoef(np.abs(Z(h))[k], v[k])[0, 1]:.3f}" for v in (1 - ((lambda q: (q[R, 9 - t0 + m] - q[:, 9]) / 61.8)(step(h, zero) @ U.T)), 1 - S)))
txt = "\n".join(out); print(txt); (HERE / "page_handover.txt").write_text(txt + "\n", encoding="utf-8")
