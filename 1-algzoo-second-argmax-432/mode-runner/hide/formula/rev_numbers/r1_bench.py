"""Numbers review of formula.md, part 1: everything that can be read from the two cached test sets and the weights.

1. The formula of section 1, written again here from the printed equation (rounded constants), against
   cand_mech.mech5 (the agent's code) and against formula_final.txt; the largest difference over all states.
2. The best possible function of the two values (9.78%?), the shares of the configurations (section 2 table),
   and their exact population values.
3. Seed 2 against seed 5 for every candidate: variance left and the scale-free measure ("within 0.06 points"?).
4. kappa_C, the launch write and the peak of the cosine, from the weights.

Run:  python -B r1_bench.py > r1_bench.txt
"""
import importlib
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FORM = HERE.parent
sys.path.insert(0, str(FORM))
from fdata import VAR_Y, CONFIGS, bench, lack          # noqa: E402
from eval_candidates import bench2, row                # noqa: E402
import cand_mech                                       # noqa: E402

VAR = VAR_Y["normal"]
P = lambda a: np.maximum(a, 0)
g = lambda e: np.cos(np.radians(42.75 * (e - 2.84)))


def printed(Mp, S, aM, aS):
    """Section 1 of formula.md, item 2, as printed."""
    diag = aS == aM
    e = np.where(diag, aM, np.abs(aS - aM))
    a_new = np.minimum(aS, aM)
    off = 0.9735 ** np.maximum(a_new - 2, 0) * (1.93 * P(Mp) + (5.04 + 1.59 * g(e) + 1.17 * (e == 1)) * P(S)) \
        - 1.17 * ((aM == 1) * P(Mp) + ((aS <= 1) & (aS < aM)) * P(S))
    return np.where(diag, (5.65 + 1.59 * g(aM)) * P(Mp), off)


def values_printed(Mp, S, aM, aS):
    return np.where(aS == aM, 6.17 * P(Mp), 1.63 * P(Mp) + 5.67 * P(S))


b2, b5 = bench(), bench2()
benches = {"seed 2": b2, "seed 5": b5}
mech5 = cand_mech.FORMULAS[next(iter(cand_mech.FORMULAS))][1]

print("== 1. the printed formula against the agent's code (cand_mech mech5) ==")
for name, b in benches.items():
    q = {k: b[k] for k in ("Mp", "S", "aMp", "aS")}
    mine, theirs = printed(b["Mp"], b["S"], b["aMp"], b["aS"]), mech5(q)
    d = np.abs(mine - theirs)
    i = d.argmax()
    left_m, _, _, rat_m = row(mine, b)
    left_t, _, _, rat_t = row(theirs, b)
    print(f"  {name}: max |printed - cand_mech| = {d.max():.4f} (state Mp={b['Mp'][i]:.2f}, S={b['S'][i]:.2f}, aMp={b['aMp'][i]}, aS={b['aS'][i]}); "
          f"99.9th percentile {np.quantile(d, 0.999):.4f}; mean {d.mean():.4f}")
    print(f"           left: printed {left_m:.3%}, cand_mech {left_t:.3%};  scale-free: printed {rat_m:.2%}, cand_mech {rat_t:.2%}")
    # by configuration, as in the table of section 5.2
    L = lack(mine, b)
    cells = [(b["v_ages"][c(b)].mean() + L[c(b)].mean()) * c(b).mean() / VAR for c in CONFIGS.values()]
    best = [b["v_ages"][c(b)].mean() * c(b).mean() / VAR for c in CONFIGS.values()]
    print(f"           by configuration (new max, new runner-up, after, before): printed " + ", ".join(f"{v:.3%}" for v in cells)
          + "  | best " + ", ".join(f"{v:.3%}" for v in best))
    vo = values_printed(b["Mp"], b["S"], b["aMp"], b["aS"])
    left_v, _, _, rat_v = row(vo, b)
    Lv = lack(vo, b)
    cv = [(b["v_ages"][c(b)].mean() + Lv[c(b)].mean()) * c(b).mean() / VAR for c in CONFIGS.values()]
    print(f"           values only, printed: left {left_v:.3%}, scale-free {rat_v:.2%};  by configuration " + ", ".join(f"{v:.3%}" for v in cv))

print("\n== 2. two values, shares ==")
print(f"  best possible function of (M_(t-1), S_t), seed 2: {b2['v_vals'].mean() / VAR:.3%}  (s.e. {b2['v_vals'].std() / np.sqrt(len(b2['v_vals'])) / VAR:.3%})")
print(f"  best possible function of the four quantities: seed 2 {b2['v_ages'].mean() / VAR:.3%}, seed 5 {b5['v_ages'].mean() / VAR:.3%}")
for name, b in benches.items():
    sh = {k: c(b).mean() for k, c in CONFIGS.items()}
    after = (b["aS"] < b["aMp"]).mean()
    print(f"  shares {name}: " + ", ".join(f"{k}: {v:.4f}" for k, v in sh.items()) + f";  aS < aMp (all 'after'): {after:.4f}")
t = np.arange(2, 10)
p_new = (1 / (t + 1)).mean()
print(f"  exact population shares (t uniform on 2..9): new maximum {p_new:.4f}; new runner-up {p_new:.4f}; "
      f"0 < aS < aMp {((t - 1) / (2 * (t + 1))).mean():.4f}; before {((t - 1) / (2 * (t + 1))).mean():.4f}; all 'after' 0.5000")

print("\n== 3. seed 2 against seed 5 for every candidate (variance left, scale-free), differences in points ==")
diffs, rdiffs = [], []
for path in sorted(FORM.glob("cand_*.py")):
    mod = importlib.import_module(path.stem)
    for fname, (npar, predict) in mod.FORMULAS.items():
        out = []
        for b in (b2, b5):
            q = {k: b[k] for k in ("Mp", "S", "aMp", "aS")}
            left, _, _, rat = row(np.asarray(predict(q), float), b)
            out.append((left, rat))
        dl, dr = 100 * (out[0][0] - out[1][0]), 100 * (out[0][1] - out[1][1])
        diffs.append(dl); rdiffs.append(dr)
        print(f"  {path.stem:11s} {fname[:45]:45s} left {out[0][0]:.3%} / {out[1][0]:.3%} (diff {dl:+.3f});  "
              f"scale-free {out[0][1]:.2%} / {out[1][1]:.2%} (diff {dr:+.2f})")
bl = [b2["v_ages"].mean() / VAR, b5["v_ages"].mean() / VAR]
print(f"  best possible: {bl[0]:.3%} / {bl[1]:.3%} (diff {100 * (bl[0] - bl[1]):+.3f})")
print(f"  range of differences: variance left {min(diffs):+.3f} to {max(diffs):+.3f} points; scale-free {min(rdiffs):+.2f} to {max(rdiffs):+.2f} points")

print("\n== 4. from the weights ==")
sys.path.insert(0, str(FORM.parents[2] / "mechanistic-report" / "hide"))
from common import COMP, ORD, W                            # noqa: E402
from modes import LAM, LEFT, RIGHT                         # noqa: E402
iC = [ORD.index(n) for n in COMP]
lr = np.real(LEFT["runner"])
kap = lr[iC] @ RIGHT["clock"][iC]
peak = 180 - np.degrees(np.angle(kap))
amp = 2 * abs(LAM["clock"] * kap)
launch = -(lr[iC] @ W[COMP, 4])
print(f"  kappa_C = {abs(kap):.4f} at {np.degrees(np.angle(kap)):.2f} deg; clock eigenvalue {abs(LAM['clock']):.4f} at {np.degrees(np.angle(LAM['clock'])):.3f} deg; runner {LAM['runner'].real:.4f}")
print(f"  write largest at phase {peak:.2f} deg;  clock write amplitude 2|lam kappa| = {amp:.3f};  launch -l[C].W[C,4] = {launch:.3f};  ratio {launch / amp:.3f}")
ph = {2: 0 + 42.75, 3: 36 + 42.75}           # phase of lam z at the event, from report_v2 section 5 (0, 36 deg at ages 1, 2)
print(f"  phase at the event: e = 2: {ph[2]:.2f}, e = 3: {ph[3]:.2f} deg (difference {ph[3] - ph[2]:.2f} deg)")
print(f"  peak e, counting back from e = 3 at 42.75 deg/step: {3 - (ph[3] - peak) / 42.75:.3f};  interpolating between e = 2 and 3: {2 + (peak - ph[2]) / (ph[3] - ph[2]):.3f}")
print(f"  cos(42.75 (1 - 2.84)) = {np.cos(np.radians(42.75 * (1 - 2.84))):.4f};  1.59 / 5.04 = {1.59 / 5.04:.4f};  360 / 42.75 = {360 / 42.75:.3f}")
