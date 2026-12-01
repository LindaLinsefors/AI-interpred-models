"""V4. (A) Spread between samples: five independent samples of 20,000 N(0,1) sequences (seeds 31..35), K = 3.
        FU of the 7 tape coordinates over all quiet states and on M_t > 0.5, and the transplants.
    (B) Another population: inputs iid Unif(-1, 1) (the distribution the network was trained on), 40,000 sequences
        (seed 41), K = 3.  Could have failed: the ranking of the candidate sets might be special to N(0,1).
Run:  python -B v4_spread_uniform.py > v4_spread_uniform.txt"""
from vb import *

SETS = [("V0 = max and runner-up", ()), ("top 3", (top(3),)), ("V0 + D", (segment("pre", 1),)), ("contenders c = 1", (contenders(1.0),)),
        ("contenders c = 0.75", (contenders(0.75),)), ("contenders c = 0 (positive)", (contenders(0.0),)), ("inputs > 0.5 S_t", (above_final(0.5),))]
COLS = ["FU all", "FU M>0.5", "tape %", "rest %", "whole %", "tape % t=9", "whole % t=9", "acc %"]

print("(A) five samples of 20,000 N(0,1) sequences (seeds 31..35), quiet states at steps 3..9, K = 3")
rows = {n: [] for n, _ in SETS}
base = []
for seed in range(31, 36):
    P = Pop(20_000, seed=seed)
    q5, q9 = P.M > 0.5, P.t == 9
    base.append([P.n, 100 * np.mean(P.ans == P.truth), P.f["cT"].var(0).sum()])
    for n, rules in SETS:
        r = evaluate(P, V(P, *rules), seed=seed)
        wsum = r["cT"].sum(1)
        rows[n].append([wsum.mean() / P.f["cT"].var(0).sum(), wsum[q5].mean() / P.f["cT"][q5].var(0).sum(), 100 * r["tape"].mean(), 100 * r["rest"].mean(),
                        100 * r["whole"].mean(), 100 * r["tape"][q9].mean(), 100 * r["whole"][q9].mean(), 100 * r["acc"].mean()])
base = np.array(base)
print(f"states per sample {base[:, 0].astype(int)}; unswapped accuracy {np.round(base[:, 1], 2)}; summed variance of c/M {np.round(base[:, 2], 2)}")
print(f"{'V':28s} | " + " | ".join(f"{c:^19s}" for c in COLS) + " |   (mean over the five samples, [min, max])")
for n, _ in SETS:
    a = np.array(rows[n])
    fmt = lambda j: (f"{a[:, j].mean():6.4f} [{a[:, j].min():.3f},{a[:, j].max():.3f}]" if j < 2 else f"{a[:, j].mean():6.2f} [{a[:, j].min():5.2f},{a[:, j].max():5.2f}]")
    print(f"{n:28s} | " + " | ".join(fmt(j) for j in range(len(COLS))) + " |")

print("\n(B) inputs iid Unif(-1, 1), 40,000 sequences (seed 41), K = 3")
P = Pop(40_000, seed=41, dist="uniform")
N = P.n
print(f"{N} quiet states; {int((P.t == 9).sum())} at t = 9; unswapped accuracy {100 * np.mean(P.ans == P.truth):.2f}% (t = 9: {100 * np.mean((P.ans == P.truth)[P.t == 9]):.2f}%); "
      f"share with M_t <= 0.5: {np.mean(P.M <= 0.5):.3f}")
cands = [("unrelated quiet state (rescaled to M)", unrelated(P)), ("V0 = max and runner-up", V(P)), ("top 3", V(P, top(3))), ("top 4", V(P, top(4))),
         ("V0 + D", V(P, segment("pre", 1))), ("contenders c = 1 (records above 0)", V(P, contenders(1.0))), ("contenders c = 0.75", V(P, contenders(0.75))),
         ("contenders c = 0.5", V(P, contenders(0.5))), ("contenders c = 0 (all positive inputs)", V(P, contenders(0.0))),
         ("inputs > 0.75 S_t (final runner-up)", V(P, above_final(0.75))), ("inputs > 0.5 S_t", V(P, above_final(0.5))),
         ("V0 + inputs of age 0, 1", V(P, ages([0, 1]))), ("V0 + all NEW", V(P, segment("new")))]
res = {}
for label, q in (("ALL STEPS 3..9", np.ones(N, bool)), ("t = 9 ONLY (FU relative to all quiet states)", P.t == 9)):
    print(label); print(HEAD)
    for name, s in cands:
        if name not in res:
            res[name] = evaluate(P, s)
        print(line(P, name, res[name], q), flush=True)
    print()
q5 = P.M > 0.5
print("FU on M_t > 0.5 (numerator and denominator from those states):")
for name, _ in cands[1:]:
    print(f"  {name:40s} {res[name]['cT'][q5].sum(1).mean() / P.f['cT'][q5].var(0).sum():.4f}")
xs = np.sort(P.x, 1)
gap = (xs[:, -2] - xs[:, -3]) / xs[:, -1]
r = res["contenders c = 0.75"]
print("\ncontenders 0.75, tape transplant, answer changed % by the gap (S - T)/M of the whole sequence:")
for a, b in ((0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 99)):
    q = (gap > a) & (gap <= b)
    print(f"  gap in ({a:.2f}, {b:.2f}]  n = {q.sum():6d}   tape {100 * r['tape'][q].mean():6.2f}   whole {100 * r['whole'][q].mean():6.2f}   unswapped accuracy {100 * np.mean((P.ans == P.truth)[q]):6.2f}")
