"""Runner, 2026-12-30 (units brainstorm, round 2). 'Equal bonus' law: does the size of a slice's bonus matter?

score(a) ~ sum over slices of [a is marked] * V(slice).  If every marked input of a slice gets the SAME bonus V > 0, and a lone
mark gets none, then the scores of all inputs but the maximum are ordered like their values, whatever V is, and the maximum
ties with the runner-up.  So V (the content of several of our lookup tables) would be a don't-care.
(1) In the 1013 zero-one histories with 2 or more marks: spread of the marked inputs' scores (max - min, sd) against the bonus
    (mean marked - mean unmarked) and the safety gap (lowest marked - highest unmarked), by number of marks; ages 0..9.
(2) How much does V vary?  By set; and with the pair (e, age).
(3) Functional test: rescale every slice's bonus by a random factor between 0.5 and 2 (the same for all marks in the slice),
    keep the conflicts and the rest: how many answers change?  Control: rescale each MARK by its own random factor instead.
Output: runner_equal.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)


def final(X):
    h = np.zeros((len(X), 16))
    for t in range(X.shape[1]):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    return h


H = final(bits); Sc = H @ U.T; mk = bits.astype(bool); n = mk.sum(1)
N = 200_000
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1313
X = sample(N, seed=SEED); R = np.arange(N)
od = np.argsort(-X, 1); V = np.maximum(np.take_along_axis(X, od, 1), 0)
g = V - np.concatenate([V[:, 1:], np.zeros((N, 1))], 1); masks = np.cumsum(1 << od, 1)
wt = np.zeros(1024); np.add.at(wt, masks.ravel(), g.ravel()); wt /= wt.sum()
mean_m = np.array([Sc[q][mk[q]].mean() if n[q] else 0 for q in range(1024)])
mean_u = np.array([Sc[q][~mk[q]].mean() if n[q] < 10 else np.nan for q in range(1024)])
sd_m = np.array([Sc[q][mk[q]].std() if n[q] else 0 for q in range(1024)])
gap = np.array([Sc[q][mk[q]].min() - Sc[q][~mk[q]].max() if 0 < n[q] < 10 else np.nan for q in range(1024)])
bonus = mean_m - mean_u
out = ["(1) zero-one histories, all ages 0..9, weighted by how often the set occurs as a slice: mean over sets", "   marks  sets   weight |  bonus (marked - unmarked)  sd over sets |  spread among the marked (sd within a set) |  lowest marked - highest unmarked"]
for k in range(1, 8):
    q = n == k; ww = wt[q] / wt[q].sum(); av = lambda v: (ww * v[q]).sum()
    out.append(f"     {k}   {q.sum():4d}   {wt[q].sum():.3f}  |      {av(bonus):+6.1f}                {np.sqrt((ww * (bonus[q] - av(bonus)) ** 2).sum()):5.1f}       |        {av(sd_m):5.2f}                            |      {av(gap):+6.1f}")
two = (n >= 2) & (n < 10); ww = wt[two] / wt[two].sum()
out.append(f"   all sets with 2+ marks: spread {np.sum(ww * sd_m[two]):.2f}, bonus {np.sum(ww * bonus[two]):.1f}, sd of the bonus between sets {np.sqrt(np.sum(ww * (bonus[two] - np.sum(ww * bonus[two])) ** 2)):.1f};  range of the bonus {bonus[two].min():.1f} .. {np.nanmax(bonus[two]):.1f}")
out += ["", "(2) two marks: bonus | difference first - second mark, by distance e (rows) and age of the second mark 0..6 (columns)"]
for e in range(1, 8):
    r = []
    for a in range(0, 7):
        if a + e <= 9:
            q = (1 << (9 - a)) + (1 << (9 - a - e)); r.append(f"{bonus[q]:5.0f} |{Sc[q][9 - a - e] - Sc[q][9 - a]:+5.1f}")
        else:
            r.append("            ")
    out.append(f"   e = {e}:  " + "   ".join(r))
h = final(X); sc = h @ U.T; ans = sc.argmax(1); y = od[:, 1]; quiet = (X[R, y] > 0) & (od[:, 0] < 8) & (od[:, 1] < 8)
slc = sum(g[:, [m]] * Sc[masks[:, m]] for m in range(10)); rest = sc - slc
rng = np.random.default_rng(0)
mm = np.where(mk, 1.0, 0.0)
out += ["", "(3) bonuses rescaled by random factors 2^u, u uniform in (-1, 1); conflicts and the rest kept: right answers | same answer, quiet final states"]
base = np.where(mk, mean_u[:, None], Sc) * 1.0                            # every marked entry put back to the unmarked mean
base[n == 0] = 0; dev = Sc - np.nan_to_num(base)
dev[n < 2] = 0                                                           # lone marks: leave as they are
for lab in ("nothing", "same factor for all marks of a slice", "own factor for every mark of every slice"):
    new = np.zeros((N, 10))
    for m in range(10):
        q = masks[:, m]
        f = np.ones((N, 10)) if lab == "nothing" else (2.0 ** rng.uniform(-1, 1, (N, 1)) * np.ones((1, 10)) if lab.startswith("same") else 2.0 ** rng.uniform(-1, 1, (N, 10)))
        new += g[:, [m]] * (Sc[q] + (f - 1) * dev[q])
    a = (new + rest).argmax(1)
    out.append(f"   {lab:42s} {np.mean((a == y)[quiet]):.3f} | {np.mean((a == ans)[quiet]):.3f}")
txt = "\n".join(out)
print(txt)
(HERE / f"runner_equal{'' if SEED == 1313 else f'_seed{SEED}'}.txt").write_text(txt + "\n", encoding="utf-8")
