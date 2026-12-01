"""V5. The remaining claims and four further attacks.  Population: quiet states at steps 3..9 of 40,000 N(0,1) sequences
(seed 51), K = 3 with transplants unless stated.
 (C) claim 3: V0 + one input of a fixed age (all ages 0..9), and the second greedy step after D (K = 2, no transplants).
 (D) claim 10: V5 = record history (top two on arrival, no floor) + every input that fired unit 5 one step after it
     arrived (rejection sampling), against the threshold rule.
 (E) control: V0 + as many OTHER inputs as the contender rule keeps, but chosen at random (the number is taken from a
     different state, so the choice is independent of the inputs).  Is it the rule or the number of inputs kept?
 (F) what is left after the contenders: add the two newest inputs (ages 0, 1), or all inputs of age >= 2.
 (G) claim 9 with donors of the same step (the investigator's unrelated donors have any step).
 (H) FU with numerator and denominator from the same group (t = 9; M_t > 0.5, per coordinate).
Run:  python -B v5_claims_attacks.py > v5_claims_attacks.txt"""
from vb import *

P = Pop(40_000, seed=51)
N = P.n
vc = P.f["cT"].var(0).sum()
print(f"{N} quiet states from 40000 sequences (seed 51); {int((P.t == 9).sum())} at t = 9; unswapped accuracy {100 * np.mean(P.ans == P.truth):.2f}%\n")

# ------------------------------------------------------------------ C
print("(C) FU of the tape coordinates, K = 2, no transplants")
quick = lambda *rules: evaluate(P, V(P, *rules), K=2, transplant=False)
r0 = quick()
print(f"  V0                                             kept 2.00   FU {fu(P, r0):.4f}")
for name, rules in ([("V0 + D (largest before the last record event)", (segment("pre", 1),)), ("V0 + third largest overall", (top(3),)),
                     ("V0 + largest after the last record event", (segment("new", 1),))] + [(f"V0 + input of age {a}", (ages([a]),)) for a in range(10)]
                    + [("V0 + D + largest after the last record event", (segment("pre", 1), segment("new", 1))), ("V0 + D + third largest overall", (segment("pre", 1), top(3))),
                       ("V0 + two largest before the last record event", (segment("pre", 2),)),
                       ("V0 + D + largest after + 2nd largest before", (segment("pre", 2), segment("new", 1)))]):
    r = quick(*rules)
    print(f"  {name:46s} kept {r['kept'].mean():4.2f}   FU {fu(P, r):.4f}", flush=True)


# ------------------------------------------------------------------ D
def states(x):
    h, out = np.zeros((len(x), 16)), []
    for j in range(x.shape[1]):
        h = np.maximum(np.outer(x[:, j], w) + h @ W.T, 0.0)
        out.append(h)
    return np.stack(out, 1)


def fired5(xr, real):
    """The input in column j made unit 5 fire one step later (columns 0..8)."""
    f = np.zeros(xr.shape, bool)
    f[:, :9] = states(xr)[:, 1:, 5] > 0
    return f & real


V4 = (top(2), arrival(2, -np.inf))
F5 = fired5(P.xr, P.real)
mask4, bound4 = fixed(P, P.xv, V4)
free5 = P.real & ~mask4 & ~F5
FAIL = []


def v5(rng, rounds=200):
    out, todo = P.xr.copy(), np.arange(N)
    for _ in range(rounds):
        new = np.where(free5[todo], draw_below(bound4[todo], free5[todo], rng), P.xr[todo])
        ok = (fired5(new, P.real[todo]) == F5[todo]).all(1)
        out[todo[ok]] = new[ok]
        todo = todo[~ok]
        if len(todo) == 0:
            break
    FAIL.append(len(todo) / N)
    assert (fixed(P, np.where(P.real, out, -np.inf), V4)[0] == mask4).all()
    return out, mask4 | F5


m75 = fixed(P, P.xv, (top(2), contenders(0.75)))[0]
n_extra = (m75.sum(1) - 2)[np.random.default_rng(7).permutation(N)]              # from another state: independent of this one's inputs
key = np.where(P.real & (COL != P.cM[:, None]) & (COL != P.cS[:, None]), np.random.default_rng(8).uniform(size=(N, 10)), 9.0)
m_rand = (np.argsort(np.argsort(key, 1), 1) < n_extra[:, None]) & (key < 9)
random_rule = lambda xv: (m_rand, np.full(xv.shape, np.inf))


def unrelated_same_t(rng):
    idx = np.arange(N)
    for t in np.unique(P.t):
        q = np.flatnonzero(P.t == t)
        idx[q] = rng.permutation(q)
    return P.xr[idx], None


cands = [("unrelated quiet state, any step", unrelated(P)), ("unrelated quiet state, same step t", unrelated_same_t),
         ("V0 = max and runner-up", V(P)),
         ("V0 + random other inputs (matched number)", V(P, random_rule)),
         ("record history, no floor (V4)", V(P, *V4[1:])),
         ("V5 = V4 + inputs that fired unit 5", v5),
         ("contenders c = 0.75", V(P, contenders(0.75))), ("contenders c = 0.5", V(P, contenders(0.5))),
         ("top 5", V(P, top(5))),
         ("contenders 0.75 + inputs of age 0, 1", V(P, contenders(0.75), ages([0, 1]))),
         ("contenders 0.75 + all inputs of age >= 2", V(P, contenders(0.75), ages(range(2, 10)))),
         ("all positive + inputs of age 0, 1", V(P, contenders(0.0), ages([0, 1])))]
res = {}
for label, q in (("\n(D-G) ALL STEPS 3..9", np.ones(N, bool)), ("t = 9 ONLY (FU relative to all quiet states)", P.t == 9)):
    print(label); print(HEAD)
    for name, s in cands:
        if name not in res:
            res[name] = evaluate(P, s)
        print(line(P, name, res[name], q), flush=True)
    print()
print(f"V5: rejection sampler failed (original kept) for {100 * np.mean(FAIL):.3f}% of states; unit 5 fired after {F5.sum(1).mean():.2f} inputs per state, "
      f"of which {(F5 & ~mask4).sum(1).mean():.2f} not already in the record history; of which not contenders (c = 0.75): {(F5 & ~m75).sum(1).mean():.2f}; "
      f"contenders that did not fire unit 5 (age >= 1): {(m75 & ~F5 & (COL < 9)).sum(1).mean():.2f}")
print(f"random control: kept {2 + m_rand.sum(1).mean():.2f} (contenders 0.75 keep {m75.sum(1).mean():.2f})\n")

# ------------------------------------------------------------------ H
q9, q5 = P.t == 9, P.M > 0.5
print("(H) FU with numerator and denominator from the same group")
print(f"{'V':44s} | all states | t = 9 only | M_t > 0.5 | per coordinate on M_t > 0.5 ({', '.join(COORD)})")
for name in ("V0 = max and runner-up", "V0 + random other inputs (matched number)", "contenders c = 0.75", "contenders 0.75 + inputs of age 0, 1", "top 5"):
    r = res[name]["cT"]
    g = lambda q: r[q].sum(1).mean() / P.f["cT"][q].var(0).sum()
    print(f"{name:44s} |   {g(np.ones(N, bool)):.4f}   |   {g(q9):.4f}   |  {g(q5):.4f}   | " + " ".join(f"{v:.4f}" for v in r[q5].mean(0) / P.f["cT"][q5].var(0)))
