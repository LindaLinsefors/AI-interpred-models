"""Juniper, 2026-12-30 (17:50).  Does a new runner-up shorten the stored lead, and what happens when it cannot?

Tests the sentence of what_it_remembers.md, section 5: "Alder's guess is that the spread [of the comparators' thresholds]
lets a new runner-up shrink the clock, which their network can't do.  Nobody has tested that."

Reading of the existing tables (thresholds_at_event.txt of 12-11, juniper_44_dent.txt): while the maximum is 1 to 4 steps old,
one comparator's threshold sits at the runner-up and one at the maximum, and the kick of the low one lifts the maximum while the
kick of the high one takes the lift away again.  A new input x between them therefore lifts the maximum by a ramp that starts at
S and stops at M, clip(x - S, 0, M - S): Alder's equation (2), kept alive for four steps.  From 5 steps on the lowest threshold is
at 0.50, 0.65, 0.62 of the lead, so a runner-up that arrives late and in the lower part of the lead passes no comparator.

Setting.  N(0,1) sequences.  Event at step t: x_t is a new runner-up, S_prev+ < x_t < M (M = maximum so far, positive;
S_prev+ = the runner-up before x_t, or 0 if that is negative); the maximum is e = t - (its position) steps old at that step;
u = (x_t - S_prev+) / (M - S_prev+) is the share of the old lead that x_t closes.  Then j inputs of 0 (j = 1, 2), then readings.

A. Which runner-up do the thresholds follow afterwards?  Threshold of comparator n for the next input = W[n].h / |w_n|, of
   neuron 4 ("top") = -W[4].h / w_4.  Regression per e:  threshold / M = a + b x_t / M + c S_prev+ / M.
   The threshold law S + p_n (M - S) with the NEW runner-up says b = 1 - p_n, c = 0.  Not updated: b = 0, c = 1 - p_n.
B. A larger input, 1.5 M, comes next.  Which input is named: the old maximum (right), the late runner-up, the newcomer, another.
   Also the deficits (ceiling minus remembered value, linear reading after one more 0) of the old maximum and of the late
   runner-up just before, and the ceiling at the runner-up's place regressed on x_t and S_prev+.
   Counterfactual for e >= 5: the input three steps after the maximum is raised to 0.95 x_t, so that the lead was already nearly
   right when x_t arrived.  Same places, same M, same x_t.
C. From the tables (K from the weights, p from a single 1; nothing measured here): the ramp sum_n K_n(e) (u - p_n(e))+ at the
   maximum's own place: where it starts, its value at u = 1, where it stops and at what value.
D. Natural sequences whose last input is a new maximum: error rate by how many steps the old runner-up arrived after (+) or
   before (-) the old maximum, and each cell's share of all the network's mistakes.

Guesses written before running:
 G1  for e = 1..3 the coefficient c of the previous runner-up is within +-0.12 for all four thresholds one step later.
 G2  for e = 5, 6, 7 and u below the lowest threshold: b within +-0.10 and c within 0.15 of 1 - p_n for all four thresholds
     (the comparators still follow the previous runner-up).
 G3  the ceiling at the late runner-up's place is then the stale one, about S_prev + 0.24 (M - S_prev) at e = 7 (my roof table at
     d = -7), so its deficit is negative when u > 0.24, and after the larger input the late runner-up is named in more than 30%
     of events with 0.3 < u < 0.6, in under 10% with u < 0.2; in the counterfactual under 10% in every bin.  At e = 6 under 15%
     everywhere, at e <= 5 under 5%.
 G4  natural last steps: the error rate is highest when the old runner-up came 7 steps after the old maximum, and that one cell
     holds 3 to 8% of all the network's mistakes.
Output: juniper_58_late_runner_up.txt  (python -B juniper_58_late_runner_up.py [seed])

Outcome (17:53, added after the run; the code above was not changed):
 G1 held (largest |c| 0.10).  G2 held for comparators 7, 6, 8 and the top (b within 0.07 of 0, c within 0.13 of 1 - p_n) and
 failed for comparator 1 (b = +0.19 to +0.22 with no comparator passed: it reads the newcomer by another path).
 G3 FAILED, and with it my story that a stale lead causes the mistakes at a later larger input.  At e = 5 and 6 the old maximum
 is named in 99.8 to 100% although the thresholds are stale; mistakes there come only when the runner-up is within a fifth of the
 lead of the maximum, as at e = 1, 2.  At e = 7 the late runner-up is named in 4, 11, 22, 27, 52% by u-bin (I had guessed over
 30% at 0.3 to 0.6), and the counterfactual with the lead known early is no better and at high u much worse (4, 7, 14, 42, 96%).
 So the (0, 7, 9) mistakes are not caused by the lead being stale.  What the table does show at e = 7: the late runner-up
 stands at its ceiling (deficit 0.02 M) and is remembered 0.05 to 0.24 M below its value, while the old maximum, at the oldest
 place, has a deficit of +0.13 M.
 G4 half: d = +7 has 20.6% wrong, level with d = -8 (21.0%); it holds 1.4% of all mistakes, not 3 to 8%.
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, step, w

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1358
N = 1_000_000
COMP = [7, 1, 6, 8]                                          # order of my tables
on = np.ones(16, bool); on[[4, 5, 9]] = False
beta = np.array([-((U[9 - a] - U[9])[on] @ w[on]) for a in range(10)])
tb = np.load(HERE / "juniper_32_tables.npz")
KA, PL = tb["KA"], tb["PL"]                                  # KA[k, age of the place at the event], PL[k, e - 1]
UB = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001])

rng = np.random.default_rng(SEED)
X = rng.standard_normal((N, 10))


def run(Xs):
    h = np.zeros((len(Xs), 16))
    for t in range(Xs.shape[1]):
        h = step(h, Xs[:, t])
    return h


def read(h, age):
    """Linear reading of the place that has age `age` (array or int) in state h: remembered value, ceiling, deficit."""
    h1 = step(h, np.zeros(len(h)))
    s0 = h1 @ U.T
    a1 = np.broadcast_to(np.asarray(age) + 1, (len(h),))
    i = np.arange(len(h))
    dU = (U[9 - a1] - U[9]) / beta[a1][:, None]
    r = (s0[i, 9 - a1] - s0[:, 9]) / beta[a1]
    C = np.einsum("ij,ij->i", h1[:, [1, 6, 7, 8]], dU[:, [1, 6, 7, 8]])
    return r, C, C - r


def analyse(Xs, te, e, M, j):
    """State after x_te and j zeros.  Returns thresholds (7, 1, 6, 8, top), readings of maximum and late runner-up, and who
    is named after a next input of 1.5 M (0 old maximum, 1 late runner-up, 2 newcomer, 3 another)."""
    h = run(Xs)
    for _ in range(j):
        h = step(h, np.zeros(len(h)))
    th = np.column_stack([h @ W[n] / abs(w[n]) for n in COMP] + [-(h @ W[4]) / w[4]])
    rM, CM, DM = read(h, e + j)
    rS, CS, DS = read(h, j)
    sc = step(h, 1.5 * M) @ U.T
    T1 = te + j + 1                                          # step at which the larger input arrives
    sc[:, :9 - T1] = -np.inf
    age = 9 - sc.argmax(1)
    who = np.where(age == e + j + 1, 0, np.where(age == j + 1, 1, np.where(age == 0, 2, 3)))
    s_now = h @ U.T                                          # added 18:02: who is named before the larger input (right: the late runner-up)
    s_now[:, :9 - (te + j)] = -np.inf
    now = (9 - s_now.argmax(1)) == j
    return dict(th=th, rM=rM, CM=CM, DM=DM, rS=rS, CS=CS, DS=DS, who=who, now=now)


def reg(y, cols):
    A = np.column_stack([np.ones(len(y))] + cols)
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return b, 1 - np.mean((y - A @ b) ** 2) / np.var(y)


rec = {}                                                     # (e, j) -> list of dicts
for te in range(2, 8):
    P = X[:, :te]
    order = np.argsort(-P, 1)
    pM = order[:, 0]
    M = P[np.arange(N), pM]
    Sp = np.maximum(P[np.arange(N), order[:, 1]], 0)
    x = X[:, te]
    ev = np.flatnonzero((M > 0) & (x < M) & (x > Sp))
    e = te - pM[ev]
    Xs = X[ev, :te + 1]
    Xc = Xs.copy()                                           # counterfactual: the input three steps after the maximum raised
    late = e >= 5
    pos = np.minimum(pM[ev] + 3, te - 1)
    Xc[late, pos[late]] = np.maximum(Xc[late, pos[late]], 0.95 * x[ev][late])
    for j in (1, 2):
        if te + j > 8:
            continue
        for ee in range(1, 8):
            g = e == ee
            if g.sum() == 0 or ee + j + 1 > 9:
                continue
            a = analyse(Xs[g], te, ee, M[ev][g], j)
            a.update(M=M[ev][g], x=x[ev][g], Sp=Sp[ev][g])
            if ee >= 5:
                c = analyse(Xc[g], te, ee, M[ev][g], j)
                a.update(who_cf=c["who"], rS_cf=c["rS"], now_cf=c["now"], DS_cf=c["DS"], DM_cf=c["DM"])
            rec.setdefault((ee, j), []).append(a)

cat = lambda L, k: np.concatenate([a[k] for a in L])
out = [f"N(0,1), {N:,} sequences, seed {SEED}.  Event: a new runner-up x_t arrives when the maximum is e steps old; then j inputs of 0."]

# ---------------------------------------------------------------- A
out.append("")
out.append("A. Thresholds for the next input, one step after the event (j = 1):  threshold / M = a + b x_t/M + c S_prev+/M.")
out.append("   For each of comparators 7, 1, 6, 8 and neuron 4 (top):  b | c | what the law gives for b if the new runner-up is followed (1 - p_n); c would be 0.")
out.append("   e   which u            events |      7: b     c   law |      1: b     c   law |      6: b     c   law |      8: b     c   law |    top: b     c   law | lowest threshold at the event (share of the lead)")
for ee in range(1, 8):
    L = rec.get((ee, 1))
    if not L:
        continue
    M, x, Sp, th = cat(L, "M"), cat(L, "x"), cat(L, "Sp"), cat(L, "th")
    u = (x - Sp) / (M - Sp)
    low = PL[:4, ee - 1].min()
    groups = [("all", np.ones(len(u), bool))] if ee <= 4 else [(f"u < {low - 0.05:.2f}", u < low - 0.05), ("u > 0.75", u > 0.75)]
    for name, g in groups:
        if g.sum() < 200:
            continue
        cells = []
        for k in range(5):
            b, _ = reg(th[g, k] / M[g], [x[g] / M[g], Sp[g] / M[g]])
            cells.append(f"{b[1]:+6.2f} {b[2]:+6.2f} {1 - PL[k, ee + 1]:+6.2f}")
        out.append(f"   {ee}   {name:14s} {g.sum():10d} | " + " | ".join(cells) + f" | {low:.2f}")
out.append("   the same two steps after the event (j = 2), b and c only:")
for ee in range(1, 7):
    L = rec.get((ee, 2))
    if not L:
        continue
    M, x, Sp, th = cat(L, "M"), cat(L, "x"), cat(L, "Sp"), cat(L, "th")
    u = (x - Sp) / (M - Sp)
    low = PL[:4, ee - 1].min()
    groups = [("all", np.ones(len(u), bool))] if ee <= 4 else [(f"u < {low - 0.05:.2f}", u < low - 0.05), ("u > 0.75", u > 0.75)]
    for name, g in groups:
        if g.sum() < 200:
            continue
        cells = [("%+6.2f %+6.2f %+6.2f" % (*reg(th[g, k] / M[g], [x[g] / M[g], Sp[g] / M[g]])[0][1:], 1 - PL[k, min(ee + 2, 8)])) for k in range(5)]
        out.append(f"   {ee}   {name:14s} {g.sum():10d} | " + " | ".join(cells))

# ---------------------------------------------------------------- B
out.append("")
out.append("B. One step after the event (j = 1) a larger input, 1.5 M, arrives.  Who is named, by e and by the share u of the old lead that the late runner-up had closed.")
out.append("   Deficit = ceiling minus remembered value, read just before the larger input, in units of M.  'stale share' = c / (b + c) in  ceiling at the runner-up's place / M = a + b x_t/M + c S_prev+/M.")
out.append("   e   u-bin       events | old maximum (right)  late runner-up  newcomer  another | deficit of the maximum  of the late runner-up  share with the runner-up's smaller | runner-up remembered at x_t + ... | counterfactual: old maximum named, late runner-up named")
for j in (1, 2):
    if j == 2:
        out.append("   the same with two inputs of 0 between (j = 2):")
    for ee in range(1, 8):
        L = rec.get((ee, j))
        if not L:
            continue
        M, x, Sp, who = cat(L, "M"), cat(L, "x"), cat(L, "Sp"), cat(L, "who")
        DM, DS, rS, CS = cat(L, "DM") / M, cat(L, "DS") / M, cat(L, "rS"), cat(L, "CS")
        u = (x - Sp) / (M - Sp)
        cf = cat(L, "who_cf") if ee >= 5 else None
        now = cat(L, "now")
        for b0, b1 in zip(UB[:-1], UB[1:]):
            g = (u >= b0) & (u < b1)
            if g.sum() < 100:
                continue
            sh = [np.mean(who[g] == k) for k in range(4)]
            line = (f"   {ee}   {b0:.1f}-{min(b1, 1):.1f}  {g.sum():10d} |      {sh[0]:.3f}             {sh[1]:.3f}        {sh[2]:.3f}    {sh[3]:.3f}  |"
                    f"        {DM[g].mean():+.3f}                {DS[g].mean():+.3f}                 {np.mean(DS[g] < DM[g]):.3f}            |        {np.mean((rS[g] - x[g]) / M[g]):+.3f}              |")
            if cf is not None:
                line += f"      {np.mean(cf[g] == 0):.3f}        {np.mean(cf[g] == 1):.3f}"
                line += f"   | cf: remembered at x_t {np.mean((cat(L, 'rS_cf')[g] - x[g]) / M[g]):+.3f}, deficits max {np.mean(cat(L, 'DM_cf')[g] / M[g]):+.3f} runner-up {np.mean(cat(L, 'DS_cf')[g] / M[g]):+.3f}, named before the larger input {np.mean(cat(L, 'now_cf')[g]):.3f}"
            line += f"   | named before the larger input: {np.mean(now[g]):.3f}"
            out.append(line)
        b, r2 = reg(CS / M, [x / M, Sp / M])
        out.append(f"       e = {ee}: ceiling at the runner-up's place / M = {b[0]:+.2f} {b[1]:+.2f} x_t/M {b[2]:+.2f} S_prev+/M  (R2 {r2:.2f});  stale share {b[2] / (b[1] + b[2]):.2f}")

# ---------------------------------------------------------------- C
out.append("")
out.append("C. The ramp at the maximum's own place, from the tables (K from the weights, p from a single 1):  lift / old lead = sum_n K_n(e) (u - p_n(e))+ ,  n = 7, 1, 6, 8, 4")
out.append("   e | starts at u = (lowest threshold with K > 0.15) | lift at u = 0.5 | at u = 1.0 | stops at u = (highest threshold with K < -0.15) | lift there | slope beyond")
ug = np.linspace(0, 1.6, 1601)
for ee in range(1, 8):
    p, K = PL[:, ee - 1], KA[:, ee]
    f = lambda uu: sum(K[k] * np.maximum(uu - p[k], 0) for k in range(5))
    start = min([p[k] for k in range(5) if K[k] > 0.15], default=np.nan)
    stop = max([p[k] for k in range(5) if K[k] < -0.15], default=np.nan)
    out.append(f"   {ee} |        {start:5.2f}                               |     {f(0.5):+.2f}       |   {f(1.0):+.2f}    |          {stop:5.2f}                                  |   {f(stop):+.2f}     |  {K.sum():+.2f}")

# ---------------------------------------------------------------- D
out.append("")
out.append("D. Natural sequences whose last input is a new maximum (x_9 above everything before, old runner-up positive).  Right answer: the old maximum.")
h = run(X[:, :9])
P = X[:, :9]
order = np.argsort(-P, 1)
pM, pS = order[:, 0], order[:, 1]
i = np.arange(N)
M8, S8 = P[i, pM], P[i, pS]
ans = (step(h, X[:, 9]) @ U.T).argmax(1)
truth = np.argsort(-X, 1)[:, 1]
ok_all = (np.sort(X, 1)[:, -2] > 0)
wrong_all = ok_all & (ans != truth)
nm = (X[:, 9] > M8) & (S8 > 0)
d = pS - pM
out.append(f"   all sequences with a positive runner-up: {ok_all.sum():,}, wrong {wrong_all.sum():,} ({wrong_all.sum() / ok_all.sum():.4f}); last input is a new maximum: {nm.sum():,}, wrong {np.sum(nm & (ans != pM)):,} ({np.sum(nm & (ans != pM)) / wrong_all.sum():.3f} of all mistakes)")
out.append("   old runner-up arrived d steps after (+) or before (-) the old maximum | cases | wrong | of which: old runner-up named, x_9 named, another | share of all the network's mistakes")
for dd in list(range(-8, 0)) + list(range(1, 9)):
    g = nm & (d == dd)
    if g.sum() < 200:
        continue
    wr = g & (ans != pM)
    out.append(f"      d = {dd:+d}   {g.sum():8d}   {wr.sum() / g.sum():.3f} |   {np.sum(wr & (ans == pS)) / max(wr.sum(), 1):.2f}   {np.sum(wr & (ans == 9)) / max(wr.sum(), 1):.2f}   {np.sum(wr & (ans != pS) & (ans != 9)) / max(wr.sum(), 1):.2f}  |  {wr.sum() / wrong_all.sum():.4f}")
out.append("   the cell d = +7 split by the share u of the old lead that the late runner-up had closed (old maximum at x_0, runner-up at x_7, x_8 anything, x_9 the new maximum):")
g7 = nm & (d == 7)
P7 = X[:, :7]
Sp7 = np.maximum(np.where(np.arange(7)[None, :] == pM[:, None], -np.inf, P7).max(1), 0)
u7 = (S8 - Sp7) / (M8 - Sp7)
for b0, b1 in zip(UB[:-1], UB[1:]):
    g = g7 & (pS == 7) & (u7 >= b0) & (u7 < b1)
    if g.sum() >= 100:
        out.append(f"      u {b0:.1f}-{min(b1, 1):.1f}: {g.sum():6d} cases, wrong {np.mean(ans[g] != pM[g]):.3f}, old runner-up named {np.mean(ans[g] == pS[g]):.3f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / f"juniper_58_late_runner_up{'' if SEED == 1358 else '_seed' + str(SEED)}.txt").write_text(txt + "\n", encoding="utf-8")
