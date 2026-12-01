"""V6. Three follow-ups.  Population: quiet states at steps 3..9 of 40,000 N(0,1) sequences (seed 61), K = 3.
 (1) Is a "contender" (input above 0.75 x the floored runner-up of the earlier inputs) the same thing as "an input that
     made unit 5 fire one step after it arrived"?  Overlap of the two sets, unit 5's firing rate against the ratio
     x_j / R_(j-1), and V = V0 + the inputs that fired unit 5 (rejection sampling) against the contender rule.
 (2) A metric without the division by M_t: FU_raw = E[Var(c | V)] / Var(c) with c in raw units (this weights a state by
     M_t^2, so the few states with a tiny maximum cannot dominate).  Also on four further samples (seeds 62..65).
 (3) What the two newest inputs add to the contenders, one at a time, and the transplant by the gap (S - T)/M.
Run:  python -B v6_unit5_raw.py > v6_unit5_raw.txt"""
from vb import *


def states(x):
    h, out = np.zeros((len(x), 16)), []
    for j in range(x.shape[1]):
        h = np.maximum(np.outer(x[:, j], w) + h @ W.T, 0.0)
        out.append(h)
    return np.stack(out, 1)


def fired5(xr, real):
    f = np.zeros(xr.shape, bool)
    f[:, :9] = states(xr)[:, 1:, 5] > 0
    return f & real


P = Pop(40_000, seed=61)
N = P.n
print(f"{N} quiet states from 40000 sequences (seed 61); {int((P.t == 9).sum())} at t = 9\n")

# ------------------------------------------------------------------ 1
F5 = fired5(P.xr, P.real)
old = P.real & (COL < 9)                                                  # inputs of age >= 1 (unit 5 has had its chance)
m75, b75 = fixed(P, P.xv, (contenders(0.75),))
R = b75 / 0.75                                                            # floored runner-up of the earlier inputs
print("(1) contenders (c = 0.75) against the inputs that fired unit 5 one step later; inputs of age >= 1 only")
print(f"    per state: contenders {(m75 & old).sum(1).mean():.2f}, fired unit 5 {F5.sum(1).mean():.2f}, both {(m75 & F5).sum(1).mean():.2f}, "
      f"contender only {(m75 & old & ~F5).sum(1).mean():.3f}, unit 5 only {(F5 & ~m75).sum(1).mean():.3f}; "
      f"the two sets are identical in {100 * np.mean(((m75 & old) == F5).all(1)):.1f}% of states")
for c in (1.0, 0.9, 0.8, 0.75, 0.7, 0.6, 0.5):
    mc = fixed(P, P.xv, (contenders(c),))[0] & old
    print(f"    c = {c:4.2f}: identical sets in {100 * np.mean((mc == F5).all(1)):5.1f}% of states; contender only {(mc & ~F5).sum(1).mean():.3f}, unit 5 only {(F5 & ~mc).sum(1).mean():.3f} per state")
pos = old & (R > 0)
ratio = np.where(pos, P.xr / np.where(R > 0, R, 1), np.nan)
print("    unit 5 firing rate by x_j / R_(j-1) (inputs of age >= 1 that had two positive predecessors):")
edges = [-9, 0, .3, .5, .6, .65, .7, .75, .8, .85, .9, 1.0, 1.5, 99]
for a, b in zip(edges[:-1], edges[1:]):
    q = pos & (ratio > a) & (ratio <= b)
    print(f"      ratio in ({a:5.2f}, {b:5.2f}]  n = {q.sum():7d}   fired {100 * F5[q].mean():6.2f}%")
q = old & (R <= 0)
print(f"    inputs with fewer than two positive predecessors: positive ones fired {100 * F5[q & (P.xr > 0)].mean():.2f}% (n = {(q & (P.xr > 0)).sum()}), "
      f"negative ones {100 * F5[q & (P.xr <= 0)].mean():.2f}% (n = {(q & (P.xr <= 0)).sum()})\n")

top2 = fixed(P, P.xv, (top(2),))[0]
keep5 = top2 | F5
free5 = P.real & ~keep5
bS = np.broadcast_to(P.S[:, None], (N, 10))
FAIL = []


def v_f5(rng, rounds=400):
    out, todo = P.xr.copy(), np.arange(N)
    for _ in range(rounds):
        new = np.where(free5[todo], draw_below(bS[todo], free5[todo], rng), P.xr[todo])
        ok = (fired5(new, P.real[todo]) == F5[todo]).all(1)
        out[todo[ok]] = new[ok]
        todo = todo[~ok]
        if len(todo) == 0:
            break
    FAIL.append(len(todo) / N)
    return out, keep5


cands = [("V0 = max and runner-up", V(P)), ("top 3", V(P, top(3))), ("V0 + D", V(P, segment("pre", 1))),
         ("contenders c = 1 (records above 0)", V(P, contenders(1.0))), ("contenders c = 0.75", V(P, contenders(0.75))),
         ("V0 + inputs that fired unit 5", v_f5),
         ("contenders c = 0 (all positive inputs)", V(P, contenders(0.0))),
         ("contenders 0.75 + input of age 0", V(P, contenders(0.75), ages([0]))),
         ("contenders 0.75 + input of age 1", V(P, contenders(0.75), ages([1]))),
         ("contenders 0.75 + inputs of age 0, 1", V(P, contenders(0.75), ages([0, 1]))),
         ("contenders 0.75 + inputs of age 0..3", V(P, contenders(0.75), ages([0, 1, 2, 3])))]
res = {}
for label, q in (("ALL STEPS 3..9", np.ones(N, bool)), ("t = 9 ONLY (FU relative to all quiet states)", P.t == 9)):
    print(label); print(HEAD)
    for name, s in cands:
        if name not in res:
            res[name] = evaluate(P, s)
        print(line(P, name, res[name], q), flush=True)
    print()
print(f"V0 + unit 5 set: rejection failed (original kept) for {100 * np.mean(FAIL):.3f}% of states\n")

# ------------------------------------------------------------------ 2
raw = lambda P, r, q=None: ((r["cT"].sum(1) * P.M ** 2)[q].mean() / (P.f["cT"] * P.M[:, None])[q].var(0).sum())
al = np.ones(N, bool)
print("(2) FU of the tape coordinates: divided by M (all states / M_t > 0.5) against raw units (all states / t = 9 only)")
for name, _ in cands:
    r = res[name]; q5 = P.M > 0.5; q9 = P.t == 9
    print(f"    {name:40s} c/M all {fu(P, r):.4f}   c/M, M > 0.5 {r['cT'][q5].sum(1).mean() / P.f['cT'][q5].var(0).sum():.4f}   raw all {raw(P, r, al):.4f}   raw t = 9 {raw(P, r, q9):.4f}")
print("    four further samples of 20,000 sequences (seeds 62..65), no transplants: c/M all | c/M, M > 0.5 | raw all")
for name, rules in (("V0 = max and runner-up", ()), ("top 3", (top(3),)), ("contenders c = 0.75", (contenders(0.75),)), ("contenders c = 0 (all positive inputs)", (contenders(0.0),))):
    out = []
    for seed in range(62, 66):
        Q = Pop(20_000, seed=seed)
        r = evaluate(Q, V(Q, *rules), transplant=False, seed=seed)
        q5 = Q.M > 0.5
        out.append([fu(Q, r), r["cT"][q5].sum(1).mean() / Q.f["cT"][q5].var(0).sum(), raw(Q, r, np.ones(Q.n, bool))])
    out = np.array(out)
    print(f"    {name:40s} " + " | ".join(" ".join(f"{v:.4f}" for v in out[:, j]) for j in range(3)))

# ------------------------------------------------------------------ 3
xs = np.sort(P.x, 1)
gap = (xs[:, -2] - xs[:, -3]) / xs[:, -1]
A, B = res["contenders c = 0.75"], res["contenders 0.75 + inputs of age 0, 1"]
print("\n(3) answer changed % by the gap (S - T)/M of the whole sequence: contenders 0.75 (tape, whole) | contenders 0.75 + ages 0, 1 (tape, whole)")
for a, b in ((0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 99)):
    q = (gap > a) & (gap <= b)
    print(f"    gap in ({a:.2f}, {b:.2f}]  n = {q.sum():6d}   {100 * A['tape'][q].mean():6.2f} {100 * A['whole'][q].mean():6.2f}  |  {100 * B['tape'][q].mean():6.2f} {100 * B['whole'][q].mean():6.2f}")
for nm, q in (("M_t > 2", P.M > 2), ("t = 9", P.t == 9), ("t = 9 and gap > 0.1", (P.t == 9) & (gap > .1))):
    print(f"    {nm:22s} n = {q.sum():6d}   {100 * A['tape'][q].mean():6.2f} {100 * A['whole'][q].mean():6.2f}  |  {100 * B['tape'][q].mean():6.2f} {100 * B['whole'][q].mean():6.2f}")
