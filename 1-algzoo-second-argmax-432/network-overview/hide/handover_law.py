"""Juniper, 2026-12-12.  At an overtaking, what do the switched-off comparators write onto the tape, and why there?

Events: x_te above the old maximum, on a prefix whose maximum and runner-up are both at least two steps old at te
and whose runner-up is positive.  e = age of the old maximum at te (2..9).
Exact: comparator n off adds kappa_n^k (x - theta_n) to mode coordinate zeta_k, kappa_n^k = l_k[n] |w_n|,
theta_n = W[n, :] h_(te-1) / |w_n|.
1. sum_n kappa_n^k per mode (if 0, the write does not contain x).
2. The write to each tape mode regressed on (M_old, S_prev+, x), by e.
3. Where the written bump sits: argmax over the entries of the inputs before te of the score piece of the write
   (four tape modes), per event; and the same from the threshold law alone,
   write_k = -(M_old - S_prev+) sum_n kappa_n^k rho_n(e), rho_n(e) the fitted coefficient of M_old in theta_n.
4. The size of the bump: entry of the old maximum minus the mean of the other earlier entries, per unit of
   M_old - S_prev+, by e; actual (median) and from the law.
Output: handover_law.txt.   Run: python -B handover_law.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                             # noqa: E402
from modes import IS_COMPLEX, LAM, LEFT, RIGHT                  # noqa: E402

ORD = np.array(ORD); COMP = [1, 6, 7, 8]; w4 = w[4]
CI = [list(ORD).index(c) for c in COMP]
MODES = ["level", "runner", "clock", "h2", "alt", "h3", "short", "trans", "echo"]
TAPE4 = ["h2", "alt", "h3", "short"]
FAC = {k: 2 if IS_COMPLEX[k] else 1 for k in MODES}
KAP = {k: LEFT[k][CI] * np.abs(w[COMP]) / w4 for k in MODES}        # write per unit of (x - theta_n), in units of w_4
READ = {k: w4 * (U[:, ORD] @ RIGHT[k]) for k in MODES}             # score piece (10 rows) per unit of zeta_k / w_4
out = ["1. sum over the four comparators of kappa_n^k (units of w_4), and the four kappa_n^k (n = 1, 6, 7, 8):"]
for k in MODES:
    s = KAP[k].sum()
    out.append(f"   {k:<7} sum = {abs(s):6.3f}   |kappa_n| = " + " ".join(f"{abs(v):5.2f}" for v in KAP[k]))
out.append("")

rng = np.random.default_rng(1213)
ev = []
for te in range(3, 10):
    X = rng.standard_normal((400_000, 10))
    pre = X[:, :te]; o = np.argsort(pre, 1); r = np.arange(len(X))
    pM, pS = o[:, -1], o[:, -2]
    Mp, Sp, x = pre[r, pM], pre[r, pS], X[:, te]
    m = (Sp > 0) & (pM <= te - 2) & (pS <= te - 2) & (x > Mp)
    h = np.zeros((int(m.sum()), 16))
    for c in range(te):
        h = np.maximum(X[m][:, c, None] * w + h @ W.T, 0)
    theta = h @ W[COMP].T / np.abs(w[COMP])
    ev.append(dict(te=np.full(len(h), te), pM=pM[m], pS=pS[m], M=Mp[m], S=Sp[m], x=x[m], theta=theta))
E = {k: np.concatenate([d[k] for d in ev]) for k in ev[0]}
n = len(E["x"]); i = np.arange(n)
e = E["te"] - E["pM"]
off = np.maximum(E["x"][:, None] - E["theta"], 0) - np.maximum(-E["theta"], 0)
write = {k: off @ KAP[k] for k in MODES}                           # change of zeta_k / w_4 made by the comparators
out.append(f"{n:,} overtakings; all four comparators off in {np.mean((E['x'][:, None] > E['theta']).all(1)):.3f}")
out.append("")
A3 = np.column_stack([E["M"], E["S"], E["x"]])
out.append("2. Write to each tape mode (units of w_4) = a M_old + b S_prev+ + c x.  |a|, |b|, |c| and the angle of a, by e")
rho = {}
for ee in range(2, 10):
    k_ = e == ee
    rho[ee] = np.linalg.lstsq(A3[k_][:, :2], E["theta"][k_], rcond=None)[0][0]      # coefficient of M_old in theta_n
    row = f"   e={ee} ({k_.sum():6d}): "
    for k in TAPE4:
        y = write[k][k_]
        if FAC[k] == 2:
            co = np.linalg.lstsq(A3[k_], np.column_stack([y.real, y.imag]), rcond=None)[0]
            co = co[:, 0] + 1j * co[:, 1]
        else:
            co = np.linalg.lstsq(A3[k_], y, rcond=None)[0]
        row += f"{k}: {abs(co[0]):5.2f} {abs(co[1]):5.2f} {abs(co[2]):5.2f} at {np.degrees(np.angle(co[0])):5.0f} deg, |a+b| {abs(co[0] + co[1]):4.2f} | "
    out.append(row)
out.append("")


def bump(wr):
    """Score piece of a write to the four tape modes: (n, 10) rows of U."""
    return sum(FAC[k] * np.real(np.multiply.outer(wr[k], READ[k])) for k in TAPE4)


def top_and_size(sc, tau, p):
    """Is the largest entry among the inputs before step tau the one at position p; and its lead over the mean of the others."""
    rows = np.arange(10)[None, :]
    earlier = (rows >= 9 - tau[:, None]) & (rows <= 8)                # ages 1..tau
    a = np.where(earlier, sc, -np.inf).argmax(1)
    ip = 9 - (tau - p)
    others = earlier & (rows != ip[:, None])
    lead = sc[i, ip] - (sc * others).sum(1) / others.sum(1)
    return a == ip, lead


gap = E["M"] - E["S"]
law = {k: -gap * np.array([KAP[k] @ rho[ee] for ee in range(2, 10)])[e - 2] for k in TAPE4}
okA, leadA = top_and_size(bump({k: write[k] for k in TAPE4}), E["te"], E["pM"])
okL, leadL = top_and_size(bump(law), E["te"], E["pM"])
okS, _ = top_and_size(bump({k: write[k] for k in TAPE4}), E["te"], E["pS"])
GC = 2 * w4 * (W[np.ix_(COMP, ORD)] @ RIGHT["clock"]) / np.abs(w[COMP])        # theta_n per unit of the clock coordinate (units of w_4)
rho_clock = np.array([np.real(LAM["clock"] ** (ee - 2) * GC) for ee in range(2, 10)])   # clock share of rho_n(e), weights alone
lawC = {k: -gap * (rho_clock @ KAP[k])[e - 2] for k in TAPE4}
okC, leadC = top_and_size(bump(lawC), E["te"], E["pM"])
CN = np.array([0.69, 0.79, 0.82, 0.73])                              # constants c_n of the closed form (formula_main_case.md, eq. 5a)
okF, _ = top_and_size(bump({k: -gap * ((rho_clock + CN) @ KAP[k])[e - 2] for k in TAPE4}), E["te"], E["pM"])
out.append("   closed form of rho_n(e) (constants c_n + clock share from the weights): largest entry is the old maximum, e = 2..9: "
           + " ".join(f"{okF[e == ee].mean():.3f}" for ee in range(2, 10)))
# level share of rho_n(e) from the weights: the level coordinate is 1.00 M_old one step after the old maximum arrived
# (neuron 4's pulse, coefficient 1), 0.92 M_old a step later (pulses of neurons 5 and 9), then grows by its eigenvalue
GL = w4 * np.real(W[np.ix_(COMP, ORD)] @ RIGHT["level"]) / np.abs(w[COMP])
lev = np.array([1.0 if ee == 2 else 0.92 * np.real(LAM["level"]) ** (ee - 3) for ee in range(2, 10)])
rho_w = rho_clock + lev[:, None] * GL
okW, _ = top_and_size(bump({k: -gap * (rho_w @ KAP[k])[e - 2] for k in TAPE4}), E["te"], E["pM"])
out.append("   level share of rho_n per unit of level coordinate, n = 1, 6, 7, 8: " + " ".join(f"{v:.3f}" for v in GL))
out.append("   rho_n(e) from the weights (level share + clock share), e = 2..9, against the fitted rho_n(e):")
for ee in range(2, 10):
    out.append(f"      e={ee}: " + " ".join(f"{v:5.2f}" for v in rho_w[ee - 2]) + " | " + " ".join(f"{v:5.2f}" for v in rho[ee]))
out.append("   level share + clock share, both from the weights: largest entry is the old maximum, e = 2..9: "
           + " ".join(f"{okW[e == ee].mean():.3f}" for ee in range(2, 10)))
part = lambda ks: top_and_size(bump({k: (write[k] if k in ks else 0 * write[k]) for k in TAPE4}), E["te"], E["pM"])[0].mean()
out.append("   real write, one tape mode at a time: " + ", ".join(f"{k} {part([k]):.3f}" for k in TAPE4)
           + f"; short + h2 {part(['short', 'h2']):.3f}")
out.append("3-4. The bump written by the comparators into the four tape modes, read as scores of the inputs before te")
out.append("   e | largest entry is the old maximum: actual write, write from the threshold law | is the old runner-up (actual) |"
           " lead of the old maximum's entry per unit of M_old - S_prev+: actual (median), law (median) | clock share of the thresholds alone, from the weights: largest entry is the old maximum, lead")
for ee in range(2, 10):
    k_ = e == ee
    out.append(f"   {ee} |  {okA[k_].mean():.3f}  {okL[k_].mean():.3f} |  {okS[k_].mean():.3f} |  {np.median(leadA[k_] / gap[k_]):6.1f}  {np.median(leadL[k_] / gap[k_]):6.1f} |  {okC[k_].mean():.3f}  {np.median(leadC[k_] / gap[k_]):6.1f}")
out.append(f"   all |  {okA.mean():.3f}  {okL.mean():.3f} |  {okS.mean():.3f}")
big = gap > 0.2 * E["M"]
out.append(f"   events with M_old - S_prev+ above 0.2 M_old ({big.mean():.2f} of all): actual {okA[big].mean():.3f}, law {okL[big].mean():.3f}")
all4 = (E["x"][:, None] > E["theta"]).all(1)
out.append("   real change, largest entry is the old maximum, split by comparators and by the old gap (share of events | rate):")
for nm, c in (("all four off", all4), ("one to three off", ~all4)):
    for gn, g in (("gap > 0.2 M_old", big), ("gap 0.05-0.2 M_old", ~big & (gap > 0.05 * E["M"])), ("gap < 0.05 M_old", gap <= 0.05 * E["M"])):
        k_ = c & g
        out.append(f"      {nm:<17} {gn:<19} {k_.mean():.3f} | {okA[k_].mean():.3f}")
(HERE / "handover_law.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
