"""Juniper, 2026-12-30 (angle 'run the explanation').  The rules as a program that holds only the units.

The program sees the inputs one by one and keeps, per sequence: a remembered value rho_i for every input so far, the
floor, and the maximum's value and position.  It never sees the network's state.  Constants it may use (all from the
weights or from one run on a single 1): the thresholds' profiles p_n(a) of equation (2) of units.md, the mark table K
(juniper_31), and the read-out gains of juniper_32.

One step, input x_t:
  thresholds   theta_n = S + p_n(a)(M - S) for the four comparators and neuron 4 ('top'); S = largest rho (not below 0),
               M = the maximum's value, a = its age.   kicks k_n = (x_t - theta_n)+
  answer       read-out rule of juniper_32 (old input i beats the newest by g_i; kinks at the thresholds)
  old inputs   'page':  nothing changes, except: a new maximum (x_t above the top) sets the old maximum to its true value, and
                        a new runner-up puts the maximum 0.11 M below itself          [units.md as written]
               'marks': rho_i += sum_n K_n(age_i) k_n                                  [the missing rule]
  newest       x_t below the top: rho_t = max(x_t, floor) - (0.038, 0.019, 0) M  (below the floor, up to the runner-up, above)
               above: it is the new maximum, rho_t = largest old rho - 0.215 x_t, and + 0.115 x_t one step later
  floor        stays / 0.4 / 0.6 of the way to x_t / 0.876 top - 0.088 x_t at a new maximum
Hybrids: the same program with the network's own thresholds, and started from the network's units at a later step.
Controls: the plain algorithm (second largest so far), the plain algorithm on noisy values, the mark table with its ages
reversed.  The number that matters: when the network is wrong, does the program name the same wrong input?
Guesses written before running: 'page' agrees with the network on under 10% of its errors; 'marks' (weights) on 25-40%;
with the network's thresholds 40-60%; the noisy plain algorithm on 10-20%.
Output: juniper_34_program.txt
"""
import os
import sys

import numpy as np

from juniper_levels import HERE

TAG = os.environ.get("JUNIPER_DATA", "")               # "" = the sample the tables were fitted on; "_seed1301" = a fresh one
d = np.load(HERE / f"juniper_30_units_data{TAG}.npz")
X, R, F, TOP, TH, ANS = (d[k] for k in ("X", "V", "F", "TOP", "TH", "ANS"))
tb = np.load(HERE / "juniper_32_tables.npz")
KA, PL, PF, beta, gain = (tb[k] for k in ("KA", "PL", "PF", "beta", "gain"))
KB = np.load(HERE / "juniper_31_marks_fitted.npy"); KB[:, 0] = 0
LATE = np.array([np.load(HERE / f"juniper_36_delayed_full_age{a}.npy") for a in range(2, 9)])
n = len(X)
idx = np.arange(n)
rng = np.random.default_rng(1310)
out = []
P = out.append


def readout(t, rho, th, top, x):
    lev = np.column_stack([th, top])
    best = np.full(n, -np.inf); who = np.full(n, t)
    for i in range(t):
        a = t - i
        g = -beta[a] * (x - rho[:, i]) + ((np.maximum(x[:, None] - lev, 0) - np.maximum(-lev, 0)) * gain[a]).sum(1)   # rho = linear reading at 0
        g = np.where(np.isfinite(g), g, -np.inf)
        who = np.where(g > best, i, who); best = np.maximum(best, g)
    return np.where(best > 0, who, t)


def top_of(rho, t):
    if t == 0:
        return np.zeros(n)
    v = np.where(np.isfinite(rho[:, :t]), rho[:, :t], -np.inf).max(1)
    return np.maximum(v, 0)


def run(version, K=None, thresholds="program", reset=None, late=None):
    """late: table (7, 14) of juniper_36, marks one and two steps after a kick and the trace of a low input, ages 2..8."""
    rho = np.full((n, 10), np.nan); Fp = np.zeros(n); Mp = np.zeros(n); pM = np.full(n, -1)
    ans = np.full((n, 10), -1)
    kp1 = np.zeros((n, 6)); kp2 = np.zeros((n, 6))
    t0 = 0
    if reset is not None:
        t0 = reset + 1
        rho[:, :t0] = R[:, reset, :t0]
        Fp = np.where(np.isfinite(F[:, reset]), F[:, reset], 0.0)
        pm = X[:, :t0].argmax(1)
        Mp = np.maximum(X[idx, pm], 0); pM = np.where(Mp > 0, pm, -1)
    for t in range(t0, 10):
        x = X[:, t]
        S = top_of(rho, t)
        a = np.clip(np.where(pM >= 0, t - pM, 1), 1, 9)
        lead = np.maximum(Mp - S, 0)
        if thresholds == "program" or t == 0:
            th = S[:, None] + PL[:4, a - 1].T * lead[:, None]; top = S + PL[4, a - 1] * lead
        elif thresholds == "true values":              # equation (2) with the true top two of the inputs so far
            srt = np.sort(X[:, :t], 1)
            Mt = np.maximum(srt[:, -1], 0); St = np.maximum(srt[:, -2], 0) if t > 1 else np.zeros(n)
            at = np.clip(t - X[:, :t].argmax(1), 1, 9)
            th = St[:, None] + PL[:4, at - 1].T * (Mt - St)[:, None]; top = St + PL[4, at - 1] * (Mt - St)
        else:
            th, top = TH[:, t - 1], TOP[:, t - 1]
        ans[:, t] = readout(t, rho, th, top, x)
        k = np.column_stack([np.maximum(x[:, None] - th, 0), np.maximum(x - top, 0)])
        # 'page', 'marks': a new maximum is whatever passes the top (neuron 4 fires), as in the network.
        # 'page2', 'mixed': a new maximum is an input above the maximum so far; one between top and maximum is a new runner-up.
        newmax = (k[:, 4] > 0) if version in ("page", "marks") else (x > Mp) & (x > 0)
        had = pM >= 0
        pinned = np.zeros(n, bool)
        if version in ("page", "page2"):
            rel = newmax & had
            rho[rel, pM[rel]] = Mp[rel]
        elif version == "marks":
            for i in range(t):
                if t - i <= 8:
                    rho[:, i] += k @ K[:, t - i]
        elif version == "mixed":                       # marks for inputs 2 or more steps old; page rules for a maximum 1 step old
            for i in range(t - 1):
                if t - i <= 8:
                    rho[:, i] += k @ K[:, t - i]
            young = had & (pM == t - 1)
            rel = young & newmax
            rho[rel, pM[rel]] = Mp[rel]
            pinned = young & ~newmax & (x >= S)
            rho[pinned, pM[pinned]] = x[pinned] - 0.11 * Mp[pinned]
        if late is not None:
            reg = np.column_stack([kp1, kp2, x, np.minimum(x, 0)])
            for i in range(t - 1):
                if 2 <= t - i <= 8:
                    rho[:, i] += reg @ late[t - i - 2]
        kp2 = kp1; kp1 = np.column_stack([k, np.maximum(x - Fp, 0)])
        st = had & (pM == t - 1) & ~newmax & ~pinned
        rho[st, pM[st]] += 0.115 * Mp[st]
        Sold = top_of(rho, t)
        ent = np.maximum(x, Fp) - np.where(x < Fp, 0.038, np.where(x < S, 0.019, 0.0)) * Mp
        rho[:, t] = np.where(newmax, Sold - 0.215 * x, ent)
        if version in ("page", "page2"):
            up = had & ~newmax & (x >= S)
            rho[up, pM[up]] = x[up] - 0.11 * Mp[up]
        Fp = np.where(newmax, np.maximum(0.876 * top - 0.088 * x, 0),
                      np.where(x >= S, Fp + 0.6 * (x - Fp), np.where(x > Fp, Fp + 0.4 * (x - Fp), Fp)))
        pM = np.where(newmax, t, pM); Mp = np.where(newmax, x, Mp)
    return ans


def truth(t):
    return np.argsort(X[:, :t + 1], 1)[:, -2]


def second(t):
    return np.sort(X[:, :t + 1], 1)[:, -2]


def line(name, ans, steps):
    a = w = agree = both = pw = same2 = tot = 0
    for t in steps:
        tr, net, pr = truth(t), ANS[:, t], ans[:, t]
        ok = (second(t) > 0) & (pr >= 0)
        nw, prw = ok & (net != tr), ok & (pr != tr)
        tot += ok.sum(); a += (ok & (pr == tr)).sum(); agree += (ok & (pr == net)).sum()
        w += nw.sum(); both += (nw & (pr == net)).sum(); pw += prw.sum(); same2 += (prw & (pr == net)).sum()
    return f"   {name:58s} {a / tot:.3f}   {agree / tot:.3f}   {both / max(w, 1):.3f}   {same2 / max(pw, 1):.3f}   ({w} | {pw})"


P(f"{n} N(0,1) sequences; states with a positive runner-up.  Floor a steps after a lone 1 (a = 1..9): " + " ".join(f"{v:+.2f}" for v in PF))
head = f"   {'':58s} right   =network   same wrong input, of the network's errors   of the program's errors   (errors: network | program)"
plain = np.column_stack([np.zeros(n, int)] + [truth(t) for t in range(1, 10)])
versions = [("plain: the second largest so far", plain)]
Mfin = X.max(1)
for sig in (0.03, 0.045, 0.06):
    noisy = np.zeros((n, 10), int)
    E = rng.standard_normal((n, 10)) * sig * Mfin[:, None]
    for t in range(1, 10):
        noisy[:, t] = np.argsort((X + E)[:, :t + 1], 1)[:, -2]
    versions.append((f"plain on values with noise of sd {sig} M", noisy))
versions += [("page: units.md as written", run("page")),
             ("page2: new maximum only above the maximum so far", run("page2")),
             ("mixed: page2 + marks (weights) on inputs 2+ steps old", run("mixed", KA)),
             ("mixed, marks fitted", run("mixed", KB)),
             ("mixed (weights), with the network's thresholds", run("mixed", KA, thresholds="network")),
             ("mixed, marks fitted, with the network's thresholds", run("mixed", KB, thresholds="network")),
             ("page2, with the network's thresholds", run("page2", thresholds="network")),
             ("page2, thresholds from the true top two", run("page2", thresholds="true values")),
             ("mixed, marks fitted, thresholds from the true top two", run("mixed", KB, thresholds="true values")),
             ("mixed, marks fitted, + late marks and low inputs' trace (fitted)", run("mixed", KB, late=LATE)),
             ("the same, with the network's thresholds", run("mixed", KB, thresholds="network", late=LATE)),
             ("marks from the weights", run("marks", KA)),
             ("marks fitted", run("marks", KB)),
             ("marks from the weights, ages reversed (control)", run("marks", KA[:, ::-1].copy())),
             ("page, with the network's thresholds", run("page", thresholds="network")),
             ("marks from the weights, with the network's thresholds", run("marks", KA, thresholds="network")),
             ("marks fitted, with the network's thresholds", run("marks", KB, thresholds="network"))]
for title, steps in (("the last step only (t = 9)", [9]), ("every step from t = 3 to 9", range(3, 10))):
    P("")
    P(title)
    P(head)
    for name, ans in versions:
        P(line(name, ans, steps))
P("")
P("started from the network's own units after step t0, then alone to the end (answer at t = 9)")
P(head)
for t0 in (8, 7, 6, 5, 4, 3):
    for name, ver, K, thr in (("marks fitted", "marks", KB, "program"), ("marks fitted, network's thresholds", "marks", KB, "network"), ("page", "page", None, "program"),
                              ("mixed, marks fitted", "mixed", KB, "program"), ("mixed, marks fitted, network's thresholds", "mixed", KB, "network"), ("page2", "page2", None, "program")):
        P(line(f"t0 = {t0}: {name}", run(ver, K, thresholds=thr, reset=t0), [9]))
    P(line(f"t0 = {t0}: mixed + late marks, network's thresholds", run("mixed", KB, thresholds="network", reset=t0, late=LATE), [9]))
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_34_program{TAG}.txt").write_text(txt + "\n", encoding="utf-8")
