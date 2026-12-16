"""Research item 3 (Runner, 2026-12-15): which unseen inputs make the constant per age cell (formula_main_case.md 4.6)?

Free per cell (zeta ~ c_M M_t + c_S S_t + c_P S_prev+ in each pair of ages) leaves 0.637%; adding one constant per cell
leaves 0.585%.  The network is exactly proportional to its inputs, so the constant must come from the fixed scale of
inputs the formula does not see.  Two groups of unseen inputs in a main-case state:
  G1 = the inputs after the event (all below S_t);
  G2 = the inputs before the event other than the old maximum and S_prev (all below S_prev).
Counterfactual: replace the positive part of a group by 0 (x -> min(x, 0)); this keeps every order relation with the
positive top values, so M_t, S_t, S_prev and the ages are unchanged.  Run the network again, and fit free per cell
with and without a constant to the new zeta_runner.  Gain = variance left without the constant minus with it.
Second round (added after the first showed no change from zeroing the positive parts): set the whole inputs of a group
to 0, negative ones too (G2 only where S_prev > 0, so that 0 stays below S_prev).  Prediction: if the constant is the
linear term +0.10 x (which acts on negative inputs as well), setting G1 to 0 removes most of the gain.
Predictions written before running the first round:
  (a) cold reader: G1 makes most of it (equation 3's +0.10 x per later input; mean of x given x < S_t is negative)
      -> zeroing G1 removes most of the gain;
  (b) G2 makes most of it -> zeroing G2 removes most of the gain;
  zeroing both should remove nearly all of it, if the network's response to negative inputs is close to nothing.
All variance-left numbers are relative to the variance of the original zeta in the main case.  Fit on 4M sequences
(seed 31), scored on 4M others (seed 32).
Output: constant_sources.txt.   Run: python -B constant_sources.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fs_main as F                                         # noqa: E402
from fs_common import natural, y_final                      # noqa: E402
from runner_given_four import L, ORD, W, w                  # noqa: E402


def data(seed, n=4_000_000):
    X, t = natural(np.random.default_rng(seed), n)
    q = F.quantities(X, t)
    m = F.mask(q, "main")
    X, t, q = X[m], t[m], {k: v[m] for k, v in q.items()}
    r = np.arange(len(X))
    ce = 9 - np.minimum(q["aM"], q["aS"])                   # event column (states are stored by age, final at 9)
    pM, pS = 9 - q["aM"], 9 - q["aS"]
    col = np.arange(10)[None, :]
    real = col >= (9 - t)[:, None]                          # columns that hold an input (the others are padding 0)
    before = np.where((col < ce[:, None]) & real, X, -np.inf)
    pP = np.argsort(before, 1)[:, -2]                       # S_prev's column
    pO = np.where(q["aS"] < q["aM"], pM, pS)                # the old maximum's column
    tops = (col == pM[:, None]) | (col == pS[:, None]) | (col == pP[:, None]) | (col == pO[:, None])
    g1 = real & (col > ce[:, None])
    g2 = real & (col < ce[:, None]) & ~tops
    ys = {}
    g2a = g2 & (q["Sv"] > 0)[:, None]                       # whole inputs to 0 only where 0 < S_prev keeps the order
    for lab, g, whole in (("original", None, False), ("G1 positive parts zeroed", g1, False),
                          ("G2 positive parts zeroed", g2, False), ("both positive parts zeroed", g1 | g2, False),
                          ("G1 set to 0 (whole inputs)", g1, True), ("G2 set to 0 where S_prev > 0", g2a, True),
                          ("both set to 0", g1 | g2a, True)):
        Xc = X if g is None else np.where(g & ((X > 0) | whole), 0.0, X)
        ys[lab] = y_final(Xc, W, w, np.array(ORD), L)
    age = 9 - np.arange(10)[None, :]
    ys["linear term of G1's negative parts"] = (L @ w[np.array(ORD)]) * np.sum(
        np.where(g1, np.minimum(X, 0) * 0.9735 ** age, 0), 1)
    cell = q["aM"] * 10 + q["aS"]
    A = np.column_stack([q["M"], q["S"], np.maximum(q["Sv"], 0)])
    return ys, A, cell, q["aS"] < q["aM"], np.minimum(q["aM"], q["aS"])


yf, Af, cf, kf, anf = data(31)
yt, At, ct, kt, ant = data(32)
var0 = yt["original"].var()
out = [f"main case, S_t > 0: {len(cf):,} fit / {len(ct):,} test states.  Variance left, relative to Var(original zeta) "
       f"= {var0:.3f}", f"{'version':34s} {'free per cell':>14s} {'+ constant':>11s} {'gain':>7s}   mean constant (a_new = 2 cells)", ""]
for lab in [k for k in yf if not k.startswith("linear")]:
    res = {}
    consts = []
    for withc in (False, True):
        pred = np.zeros_like(yt[lab])
        for c in np.unique(cf):
            sf, st = cf == c, ct == c
            Xf = np.column_stack([Af[sf], np.ones(sf.sum())]) if withc else Af[sf]
            Xt = np.column_stack([At[st], np.ones(st.sum())]) if withc else At[st]
            b = np.linalg.lstsq(Xf, yf[lab][sf], rcond=None)[0]
            pred[st] = Xt @ b
            if withc and anf[sf][0] == 2:
                consts.append(b[-1])
        res[withc] = np.mean((yt[lab] - pred) ** 2) / var0
    out.append(f"{lab:34s} {res[False]:13.3%} {res[True]:11.3%} {res[False] - res[True]:7.3%}   "
               f"{np.mean(consts):+.3f} ({np.min(consts):+.2f} to {np.max(consts):+.2f})")
d1 = (yt["original"] - yt["G1 positive parts zeroed"])
d2 = (yt["original"] - yt["G2 positive parts zeroed"])
out += ["", f"mean effect on zeta of the positive parts of G1: {d1.mean():+.3f}, of G2: {d2.mean():+.3f} (mean original zeta {yt['original'].mean():.3f})"]
neg1 = yt["G1 positive parts zeroed"] - yt["G1 set to 0 (whole inputs)"]
lin = yt["linear term of G1's negative parts"]
out.append(f"effect of G1's negative parts on zeta: mean {neg1.mean():+.3f}; the linear term c x (c = l . w = "
           f"{L @ w[np.array(ORD)]:+.3f}, carried by 0.9735 per step) predicts mean {lin.mean():+.3f}; regression of the "
           f"effect on the linear term: slope {np.polyfit(lin, neg1, 1)[0]:.2f}, R2 {np.corrcoef(lin, neg1)[0, 1] ** 2:.2f}")
txt = "\n".join(out)
print(txt)
(HERE / "constant_sources.txt").write_text(txt + "\n", encoding="utf-8")
