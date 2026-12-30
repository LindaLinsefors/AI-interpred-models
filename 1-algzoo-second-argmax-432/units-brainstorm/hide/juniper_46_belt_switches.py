"""Juniper, 2026-12-30.  Open point 3 of compare_1230.md: which belt neurons are switched off when, and what that does.

juniper_42: the best linear rule over the units misses the next remembered values by 0.03-0.06 M at ages 2, 6, 7, 8, and adding how
far neurons 0, 3, 10-15 and 2 are below zero repairs it.  So these switches are what the unit table lacks.  Three questions:
A. WHEN is each of them off?  Share of states and mean clipped amount (minus the pre-activation where it is negative) by the age
   of the maximum, and beside it the pre-activation in the response to a single input of 1 (P_n(a), a = age of that input).
B. HOW MUCH, in terms the unit table already has?  (i) the lead times the single-1 profile, (M - S) P_n(a_M), nothing fitted;
   (ii) the sum over all height slices (Lyra's cut) as the fuller version, nothing fitted either.
C. WHAT DOES IT DO?  Let the neuron be negative for that one step ('un-clip') and read the remembered values (linear reading of
   juniper_30) of the maximum, the runner-up and the other old inputs with and without.

Guesses written before running (16:02):
 1. neurons 0, 11, 10 are off mainly when the maximum is 2, 5, 6 steps old (known for the last step from report_v2 section 8.1);
    neurons 3 and 15 have no single age.
 2. the clipped amount of neuron 0 with the maximum 2 steps old is 4.4 (M - S) to within 15% of its variance, and P_0(2) is about -4.4.
 3. un-clipping neuron 0 there raises the maximum's remembered value by about 0.2 (M - S)  (2.90 * 4.4 / 61.8) and moves the
    runner-up's by less than a quarter of that: the clip keeps the lead out of the maximum's remembered value at that age.
 4. neurons 11 and 10 do the same at ages 5 and 6, with 0.05 to 0.2 of the lead.
 5. un-clipping all nine at one step puts the maximum's remembered value above the runner-up's in more than half of the states
    at age 2, and in under 10% at ages 3 and 4.
 6. the sum over height slices predicts the nine pre-activations with less than 10% of their variance left.
States: steps t = 3..9 of the 30,000 sequences of juniper_30 (seed 1300), runner-up above 0.2 of the maximum.
Output: juniper_46_belt_switches.txt
"""
import os
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

NEUR = [0, 3, 15, 10, 11, 14, 12, 13, 2]
TAG = os.environ.get("JUNIPER_DATA", "")                     # "_seed1301" for the second sample
d = np.load(HERE / f"juniper_30_units_data{TAG}.npz")
X, H = d["X"], d["H"]
n = len(X)
zero = np.zeros(n)
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
out = []


def remembered(h, t):
    """Linear reading: one more input of 0, score of each old place against the newest place, in input units.  Column = position."""
    s0 = step(h, zero) @ U.T
    r = np.full((n, 10), np.nan)
    for j in range(min(t + 1, 9)):
        r[:, t - j] = (s0[:, 9 - (j + 1)] - s0[:, 9]) / beta[j + 1]
    return r


def slice_sum(t):
    """Sum over height slices of the pre-activations at step t: each slice is the run on the 0-1 history 'input reaches this height'."""
    srt = -np.sort(-X[:, :t + 1], 1)
    hts = np.maximum(np.column_stack([srt, np.zeros(n)]), 0)
    tot = np.zeros((n, 16))
    for k in range(t + 1):
        wt = hts[:, k] - hts[:, k + 1]
        ind = ((X[:, :t + 1] >= srt[:, k, None]) & (srt[:, k, None] > 0)).astype(float)
        h = np.zeros((n, 16))
        for s in range(t + 1):
            pre = h @ W.T + ind[:, s, None] * w
            h = np.maximum(pre, 0)
        tot += wt[:, None] * pre
    return tot


# single input of 1: pre-activation by age
P = np.zeros((10, 16))
h = np.zeros((1, 16))
for a in range(10):
    pre = h @ W.T + (1.0 if a == 0 else 0.0) * w
    P[a] = pre[0]
    h = np.maximum(pre, 0)

rec = {k: [] for k in ("aM", "aS", "M", "S", "pre", "sl", "dM", "dS", "dO", "vM", "vS")}
for t in range(3, 10):
    pre = H[:, t - 1] @ W.T + X[:, t, None] * w
    h = H[:, t]
    assert np.allclose(np.maximum(pre, 0), h)
    order = np.argsort(X[:, :t + 1], 1)
    pM, pS = order[:, -1], order[:, -2]
    M, S = X[np.arange(n), pM], X[np.arange(n), pS]
    ok = S > 0.2 * M
    r0 = remembered(h, t)
    others = np.ones((n, 10), bool)
    others[np.arange(n), pM] = False
    others[np.arange(n), pS] = False
    others &= np.isfinite(r0)
    dM, dS, dO = [], [], []
    for nn in NEUR + ["all"]:
        h2 = h.copy()
        cols = NEUR if nn == "all" else [nn]
        h2[:, cols] = pre[:, cols]
        r2 = remembered(h2, t)
        dM.append(r2[np.arange(n), pM] - r0[np.arange(n), pM])
        dS.append(r2[np.arange(n), pS] - r0[np.arange(n), pS])
        dif = np.where(others, r2 - r0, 0.0)
        dO.append(np.sqrt((dif ** 2).sum(1) / np.maximum(others.sum(1), 1)))
    good = ok & np.isfinite(r0[np.arange(n), pM]) & np.isfinite(r0[np.arange(n), pS])
    rec["aM"].append((t - pM)[good]); rec["aS"].append((t - pS)[good])
    rec["M"].append(M[good]); rec["S"].append(S[good])
    rec["pre"].append(pre[good][:, NEUR]); rec["sl"].append(slice_sum(t)[good][:, NEUR])
    rec["dM"].append(np.column_stack(dM)[good]); rec["dS"].append(np.column_stack(dS)[good]); rec["dO"].append(np.column_stack(dO)[good])
    rec["vM"].append(r0[np.arange(n), pM][good]); rec["vS"].append(r0[np.arange(n), pS][good])
R = {k: np.concatenate(v) for k, v in rec.items()}
aM, aS, M, S = R["aM"], R["aS"], R["M"], R["S"]
lead = M - S
clip = np.maximum(-R["pre"], 0)
N = len(M)
ages = range(0, 9)
hdr = "   neuron | " + " ".join(f"a_M={a:d}".rjust(8) for a in ages)

out.append(f"{N} states (steps 3..9, runner-up above 0.2 of the maximum).  States by age of the maximum a_M = 0..8: " + " ".join(str(int((aM == a).sum())) for a in ages))
out.append("\nA1. share of states in which the neuron is off (%), by age of the maximum")
out.append(hdr)
for i, nn in enumerate(NEUR):
    out.append(f"   {nn:6d} | " + " ".join(f"{100 * np.mean(clip[aM == a, i] > 0):8.1f}" for a in ages))
out.append("\nA2. mean clipped amount in units of M (all states of that age, zero where the neuron is on)")
out.append(hdr)
for i, nn in enumerate(NEUR):
    out.append(f"   {nn:6d} | " + " ".join(f"{np.mean(clip[aM == a, i] / M[aM == a]):8.3f}" for a in ages))
out.append("\nA3. pre-activation in the response to a single input of 1, by its age a (negative = the neuron is off)")
out.append("   neuron | " + " ".join(f"a={a:d}".rjust(8) for a in range(10)))
for nn in NEUR:
    out.append(f"   {nn:6d} | " + " ".join(f"{P[a, nn]:8.2f}" for a in range(10)))
out.append("\nA4. share of states in which the neuron is off (%), by age of the runner-up a_S (all ages of the maximum)")
out.append("   neuron | " + " ".join(f"a_S={a:d}".rjust(8) for a in ages))
for i, nn in enumerate(NEUR):
    out.append(f"   {nn:6d} | " + " ".join(f"{100 * np.mean(clip[aS == a, i] > 0):8.1f}" for a in ages))

out.append("\nB. the pre-activation predicted with nothing fitted.  Variance left (of the pre-activation over all states | of the clipped amount), and share of states with on/off right:")
out.append("   neuron |  lead x single-1 profile: pre  clip  on/off |  S x profile(tie) + lead x profile: n.a. |  sum over height slices: pre  clip  on/off")
lone = lead[:, None] * P[aM][:, NEUR]
for i, nn in enumerate(NEUR):
    y = R["pre"][:, i]
    res = []
    for pred in (lone[:, i], R["sl"][:, i]):
        c0, c1 = np.maximum(-y, 0), np.maximum(-pred, 0)
        res.append((np.mean((y - pred) ** 2) / np.var(y), np.mean((c0 - c1) ** 2) / max(np.var(c0), 1e-12), np.mean((y < 0) == (pred < 0))))
    out.append(f"   {nn:6d} |  {res[0][0]:8.3f} {res[0][1]:6.3f} {res[0][2]:6.3f}                              |  {res[1][0]:8.3f} {res[1][1]:6.3f} {res[1][2]:6.3f}")
out.append("   clipped amount against the lead, in the cell where the neuron is off most (least squares through zero; variance of the clipped amount left; -P_n(a_M) beside it):")
for i, nn in enumerate(NEUR[:7]):
    a = max(ages, key=lambda q: np.mean(clip[aM == q, i] / M[aM == q]))
    g = aM == a
    k = (lead[g] @ clip[g, i]) / (lead[g] @ lead[g])
    out.append(f"   neuron {nn:2d}, a_M = {a}: clipped amount = {k:5.2f} (M - S), {np.mean((clip[g, i] - k * lead[g]) ** 2) / np.var(clip[g, i]):.3f} left;  -P = {-P[a, nn]:5.2f};"
               f"  with the slices' prediction {np.mean((clip[g, i] - np.maximum(-R['sl'][g, i], 0)) ** 2) / np.var(clip[g, i]):.3f} left")

out.append("\nC1. un-clip one neuron for one step: mean change of the MAXIMUM's remembered value, in units of M (all states of that age)")
out.append(hdr)
for i, nn in enumerate(NEUR + ["all"]):
    out.append(f"   {str(nn):>6} | " + " ".join(f"{np.mean(R['dM'][aM == a, i] / M[aM == a]):8.3f}" for a in ages))
out.append("C2. the same for the RUNNER-UP's remembered value")
out.append(hdr)
for i, nn in enumerate(NEUR + ["all"]):
    out.append(f"   {str(nn):>6} | " + " ".join(f"{np.mean(R['dS'][aM == a, i] / M[aM == a]):8.3f}" for a in ages))
out.append("C3. the same for the other old inputs (rms over them and over states)")
out.append(hdr)
for i, nn in enumerate(NEUR + ["all"]):
    out.append(f"   {str(nn):>6} | " + " ".join(f"{np.sqrt(np.mean((R['dO'][aM == a, i] / M[aM == a]) ** 2)):8.3f}" for a in ages))
out.append("C4. per unit of lead: change of the maximum's remembered value = k (M - S), least squares through zero (k | variance of the change left)")
out.append(hdr)
for i, nn in enumerate(NEUR + ["all"]):
    cells = []
    for a in ages:
        g = aM == a
        k = (lead[g] @ R["dM"][g, i]) / (lead[g] @ lead[g])
        cells.append(f"{k:5.2f}|{np.mean((R['dM'][g, i] - k * lead[g]) ** 2) / max(np.var(R['dM'][g, i]), 1e-12):4.2f}")
    out.append(f"   {str(nn):>6} | " + " ".join(c.rjust(10) for c in cells))
out.append("C5. how far the maximum is remembered below the runner-up, in units of M (mean), as it is | with all nine un-clipped at this step;  share of states with the maximum's remembered value ABOVE the runner-up's: as it is | un-clipped")
for a in ages:
    g = aM == a
    dent0 = (R["vS"][g] - R["vM"][g]) / M[g]
    dent1 = (R["vS"][g] + R["dS"][g, -1] - R["vM"][g] - R["dM"][g, -1]) / M[g]
    out.append(f"   a_M = {a}: {np.mean(dent0):6.3f} | {np.mean(dent1):6.3f}      {np.mean(dent0 < 0):.3f} | {np.mean(dent1 < 0):.3f}")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_46_belt_switches{TAG}.txt").write_text(txt + "\n", encoding="utf-8")
