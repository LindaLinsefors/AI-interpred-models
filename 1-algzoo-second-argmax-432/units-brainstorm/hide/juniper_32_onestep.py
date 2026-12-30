"""Juniper, 2026-12-30 (angle 'run the explanation').  One step at a time: which rule predicts which unit, and how well.

Uses the measured units of juniper_30 (remembered values R, floor F, top, thresholds) BEFORE x_t and predicts them AFTER x_t.
0. Read-out.  Given the units before x_t and x_t itself, which input does the network name at step t?  Rule: the old input i
   beats the newest by  g_i(x) = -beta(a_i)(x - r_i) + sum_n dU(a_i, n)|w_n| [(x - theta_n)+ - (r_i - theta_n)+]  (n = the four
   comparators and neuron 4, dU = score row of the old input minus score row of the newest); name the newest if all g_i < 0,
   else the largest g_i.  Exact if no other neuron switches with x.
1. Old inputs.  r after x_t = r before + sum_n K_n(age) k_n,  k_n = (x_t - theta_n)+.   K fitted (juniper_31), K from the
   weights, K from the weights with thresholds from equation (2) of units.md; control: K with its ages reversed.
2. The newest input's own remembered value one step after it arrives; the floor; the top.
Guesses written before running: read-out agrees with the network in more than 98% of states; marks from the weights leave an
rms error below 0.08 M for the maximum and the runner-up at every kind of step; with thresholds from equation (2) the error
at most doubles; the reversed table is worse than no marks at all.
Output: juniper_32_onestep.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, levels, step, w

d = np.load(HERE / "juniper_30_units_data.npz")
X, R, F, TOP, TH, ANS, XS = d["X"], d["V"], d["F"], d["TOP"], d["TH"], d["ANS"], d["XSTAR"]
n = len(X)
idx = np.arange(n)
KB = np.load(HERE / "juniper_31_marks_fitted.npy")
KB[:, 0] = 0
COMP = [7, 1, 6, 8]
NRN = COMP + [4]
D = np.ones(16); D[4] = 0; D[9] = 0
KA = np.array([[(U[9 - (a + 1)] - U[9]) @ (D * W[:, k] * abs(w[k])) / 61.8 for a in range(9)] for k in NRN])
hl = np.zeros((1, 16)); xs = np.zeros(10); xs[0] = 1; st = []
for k in range(9):
    hl = step(hl, xs[[k]]); st.append(hl[0].copy())
lone = levels(np.array(st), claimed=False)
PL = np.array([lone[f"L{k}"] for k in NRN])                      # PL[n, a-1]: threshold a steps after a lone 1
PF = lone["L5"]
on = np.ones(16, bool); on[[4, 5, 9]] = False
dU = np.array([U[9 - a] - U[9] for a in range(10)])              # dU[a]: row of the input a steps old minus row of the newest
beta = -(dU[:, on] @ w[on])                                      # slope below all thresholds
gain = np.array([dU[:, k] * abs(w[k]) for k in NRN]).T           # gain[a, n]
out = []
P = out.append
q = lambda v: "%+.3f [%+.3f, %+.3f]" % tuple(np.nanquantile(v, [0.5, 0.1, 0.9]))
P(f"{n} N(0,1) sequences.  beta(a), the score an input unit is worth against an old input a = 1..9 steps old: " + " ".join(f"{v:.1f}" for v in beta[1:]))


def stats(t):
    """True top two of x_0..x_(t-1): values, positions."""
    order = np.argsort(-X[:, :t], 1)
    return X[idx, order[:, 0]], X[idx, order[:, 1]], order[:, 0], order[:, 1]


def readout(t, r, th, top, x):
    """Position named at step t from remembered values r (n, t), thresholds th (n, 4), top and x_t."""
    lev = np.column_stack([th, top])
    best = np.full(n, -np.inf); who = np.full(n, t)
    for i in range(t):
        a = t - i
        g = -beta[a] * (x - r[:, i]) + ((np.maximum(x[:, None] - lev, 0) - np.maximum(-lev, 0)) * gain[a]).sum(1)   # r = linear reading at 0
        g = np.where(np.isfinite(g), g, -np.inf)
        who = np.where(g > best, i, who); best = np.maximum(best, g)
    return np.where(best > 0, who, t)


# ------------------------------------------------------------------ 0. read-out
P("")
P("0. Read-out from the measured units before x_t: share of states where it names the input the network names")
for t in range(2, 10):
    pred = readout(t, R[:, t - 1, :t], TH[:, t - 1], TOP[:, t - 1], X[:, t])
    plain = np.where(X[:, t] > XS[:, t - 1], t, np.nanargmax(np.where(np.isfinite(R[:, t - 1, :t]), R[:, t - 1, :t], -9), 1))
    M_, S_, pM, pS = stats(t)
    ok = (S_ > 0.2 * M_)
    P(f"   t = {t}: all states {np.mean(pred == ANS[:, t]):.4f}; with S > 0.2 M {np.mean(pred[ok] == ANS[ok, t]):.4f};"
      f"   without the kink terms (largest remembered value, or the newest if above all) {np.mean(plain[ok] == ANS[ok, t]):.4f};"
      f"   x_t above the top: {np.mean(pred[ok & (X[:, t] > TOP[:, t - 1])] == ANS[ok & (X[:, t] > TOP[:, t - 1]), t]):.4f} against {np.mean(plain[ok & (X[:, t] > TOP[:, t - 1])] == ANS[ok & (X[:, t] > TOP[:, t - 1]), t]):.4f}")

# ------------------------------------------------------------------ 1. old inputs
kinds = ["below the floor", "floor to runner-up", "runner-up to top", "above the top"]
classes = ["maximum", "runner-up", "others"]
models = ["no change", "marks fitted", "marks from weights", "weights + eq. (2)", "ages reversed"]
acc = {(k, c, m): [0.0, 0] for k in kinds for c in classes for m in models}
for t in range(3, 10):
    M_, S_, pM, pS = stats(t)
    x = X[:, t]
    base = (S_ > 0.2 * M_)
    kick = np.column_stack([np.maximum(x - TH[:, t - 1, c], 0) for c in range(4)] + [np.maximum(x - TOP[:, t - 1], 0)])
    aM = np.clip(t - pM, 1, 9)
    th2 = S_[:, None] + PL[:, aM - 1].T * (M_ - S_)[:, None]                 # equation (2), true S and M
    kick2 = np.maximum(x[:, None] - th2, 0)
    Fl, Tp, Sx = F[:, t - 1], TOP[:, t - 1], XS[:, t - 1]
    kd = np.select([x < Fl, x < Sx, x < Tp], [0, 1, 2], 3)
    for i in range(max(0, t - 8), t):
        a = t - i
        y0, y1 = R[:, t - 1, i], R[:, t, i]
        cl = np.select([pM == i, pS == i], [0, 1], 2)
        preds = {"no change": y0, "marks fitted": y0 + kick @ KB[:, a], "marks from weights": y0 + kick @ KA[:, a],
                 "weights + eq. (2)": y0 + kick2 @ KA[:, a], "ages reversed": y0 + kick @ KA[:, 9 - a]}
        for m, pr in preds.items():
            e = (pr - y1) / M_
            for k in range(4):
                for c in range(3):
                    g = base & (kd == k) & (cl == c) & np.isfinite(e)
                    acc[kinds[k], classes[c], m][0] += np.sum(e[g] ** 2); acc[kinds[k], classes[c], m][1] += g.sum()
P("")
P("1. Old inputs: rms error of the predicted remembered value after x_t, in units of M (t = 3..9, S > 0.2 M)")
P(f"   {'x_t is':20s} {'old input':10s} {'cases':>8s}  " + "  ".join(f"{m:>19s}" for m in models))
for k in kinds:
    for c in classes:
        cnt = acc[k, c, models[0]][1]
        P(f"   {k:20s} {c:10s} {cnt:8d}  " + "  ".join(f"{np.sqrt(acc[k, c, m][0] / max(acc[k, c, m][1], 1)):19.3f}" for m in models))

# ------------------------------------------------------------------ 2. the newest input, the floor, the top
P("")
P("2. The newest input one step after it arrives, the floor and the top (units of M before x_t; above the top: of x_t)")
rows = {k: {"entry": [], "floor": [], "top": [], "n": 0} for k in kinds}
ent2 = []
for t in range(3, 9):
    M_, S_, pM, pS = stats(t)
    x = X[:, t]
    base = (S_ > 0.2 * M_)
    Fl, Tp, Sx = F[:, t - 1], TOP[:, t - 1], XS[:, t - 1]
    kd = np.select([x < Fl, x < Sx, x < Tp], [0, 1, 2], 3)
    for k in range(4):
        g = base & (kd == k)
        sc = M_ if k < 3 else x
        ref = np.maximum(x, Fl) if k < 3 else M_                           # above the top: against the new runner-up's value
        rows[kinds[k]]["entry"].append(((R[:, t, t] - ref) / sc)[g])
        rule = [Fl, Fl + 0.4 * (x - Fl), Fl + 0.6 * (x - Fl), 0.876 * Tp - 0.088 * x][k]
        rows[kinds[k]]["floor"].append(((F[:, t] - rule) / sc)[g])
        rows[kinds[k]]["top"].append(((TOP[:, t] - (Tp if k < 3 else x)) / sc)[g])
    g = base & (kd == 3)
    ent2.append(np.column_stack([(R[:, t, t] - M_)[g] / x[g], (R[:, t + 1, t] - np.maximum(M_, X[:, t + 1]))[g] / x[g], (X[:, t + 1] < M_)[g]]))
for k in kinds:
    r = rows[k]
    e, f, tp = (np.concatenate(r[v]) for v in ("entry", "floor", "top"))
    P(f"   {k:20s} newest: r - {'max(x, F)' if k != kinds[3] else 'new runner-up'} {q(e)} sd {np.nanstd(e):.3f};   floor - rule {q(f)} sd {np.nanstd(f):.3f};   top - {'old top' if k != kinds[3] else 'x'} {q(tp)} sd {np.nanstd(tp):.3f}")
e2 = np.vstack(ent2)
low = e2[:, 2] > 0
P(f"   a new maximum's remembered value minus the runner-up's value, in units of the new maximum: at once {q(e2[:, 0])}; one step later (next input below the runner-up) {q(e2[low, 1])}")
np.savez(HERE / "juniper_32_tables.npz", KA=KA, PL=PL, PF=PF, beta=beta, gain=gain)
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_32_onestep.txt").write_text(txt + "\n", encoding="utf-8")
