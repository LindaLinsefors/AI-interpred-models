"""Re-check of the rewritten mode-runner/formula.md (2026-11-25, after the three reviews).

1. The two formulas of section 1 exactly as printed now (values only: cases S_t < M_(t-1) and S_t = M_(t-1); with the
   ages: off the diagonal the young step on S_t+ is 1[a_S <= 1]) against formula_final.py's values_only and with_ages
   (whose condition is [a_S <= 1 and a_S < a_M]) on both test sets.  formula_final.py has no __main__ guard, so its
   function definitions are taken from the file with ast and the script part is not run.
2. The indicators [a_S <= 1] and [a_S <= 1 and a_S < a_M] off the diagonal, on every possible pair of ages.
3. The printed formula against the agent's code (cand_mech mech5, unrounded numbers).
4. Scores of the printed formulas: variance left overall and per configuration, scale-free; both test sets.
5. Arithmetic quoted in formula.md, and the seed-2 / seed-5 comparison of eval_candidates.txt.

Run:  python -B recheck_formula.py > recheck_formula.txt      (about 10 s)
"""
import ast
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FORMULA = HERE.parent
sys.path.insert(0, str(FORMULA))
sys.path.insert(0, str(FORMULA.parent))
from fdata import CONFIGS, VAR_Y, bench, lack     # noqa: E402
from eval_candidates import bench2               # noqa: E402
import cand_mech                                 # noqa: E402

VAR = VAR_Y["normal"]
MECH5 = cand_mech.FORMULAS[next(iter(cand_mech.FORMULAS))][1]

# ---- formula_final.py's own definitions (P, g, values_only, with_ages), without its script part
tree = ast.parse((FORMULA / "formula_final.py").read_text(encoding="utf-8"))
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef)
        or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("P", "g") for t in n.targets))]
ns = {"np": np}
exec(compile(ast.Module(body=keep, type_ignores=[]), "formula_final_defs", "exec"), ns)
FF_VALUES, FF_AGES = ns["values_only"], ns["with_ages"]

P = lambda a: np.maximum(a, 0)
cosd = lambda deg: np.cos(np.radians(deg))


def printed_values(Mp, S, aM, aS):
    """formula.md section 1, item 1, as printed: the case is read from the values."""
    return np.where(S < Mp, 1.63 * P(Mp) + 5.67 * P(S), 6.17 * P(Mp))        # S_t <= M_(t-1) always


def printed_ages(Mp, S, aM, aS):
    """formula.md section 1, item 2, as printed (e = a_M on the diagonal, a_new = min(a_S, a_M) off it)."""
    diag = aS == aM
    e = np.where(diag, aM, np.abs(aS - aM))
    a_new = np.minimum(aS, aM)
    off = (0.9735 ** np.maximum(a_new - 2, 0)
           * (1.93 * P(Mp) + (5.04 + 1.59 * cosd(42.75 * (e - 2.84)) + 1.17 * (e == 1)) * P(S))
           - 1.17 * ((aM == 1) * P(Mp) + (aS <= 1) * P(S)))
    return np.where(diag, (5.65 + 1.59 * cosd(42.75 * (aM - 2.84))) * P(Mp), off)


def scores(f, b):
    L = lack(f, b)
    left = (b["v_ages"].mean() + L.mean()) / VAR
    cells = [((b["v_ages"][c(b)] + L[c(b)]).mean() * c(b).mean() / VAR) for c in CONFIGS.values()]
    pos = b["S"] > 0.2
    ratio = ((b["v_ages"][pos] + L[pos]) / b["Mp"][pos] ** 2).mean() / (b["y"][pos] / b["Mp"][pos]).var()
    return left, cells, ratio


print("== 1, 3, 4: the printed formulas on the two test sets ==")
summary = {}
for name, b in (("seed 2", bench()), ("seed 5", bench2())):
    Mp, S, aM, aS = b["Mp"], b["S"], b["aMp"], b["aS"]
    off = aS != aM
    print(f"\n{name}: {len(Mp):,} states;  S_t > M_(t-1) anywhere: {bool(np.any(S > Mp))};  "
          f"(S_t == M_(t-1)) == (a_S == a_M) everywhere: {bool(np.array_equal(S == Mp, aS == aM))}")
    same_ind = np.array_equal((aS <= 1)[off], ((aS <= 1) & (aS < aM))[off])
    print(f"  off the diagonal, [a_S <= 1] == [a_S <= 1 and a_S < a_M] on every state: {same_ind}")
    for label, mine, theirs in (("values only", printed_values, FF_VALUES), ("with the ages", printed_ages, FF_AGES)):
        d = np.abs(mine(Mp, S, aM, aS) - theirs(Mp, S, aM, aS))
        print(f"  {label:14s} printed (formula.md) against formula_final.py: max |difference| {d.max():.3e}, "
              f"states that differ: {int((d > 0).sum())}")
    f = printed_ages(Mp, S, aM, aS)
    m = np.asarray(MECH5(dict(Mp=Mp, S=S, aMp=aM, aS=aS)), float)
    d = np.abs(f - m)
    k = int(np.argmax(d))
    print(f"  printed with the ages against cand_mech mech5 (unrounded): max {d.max():.4f} (Mp = {Mp[k]:.2f}, S = {S[k]:.2f}, "
          f"a_M = {aM[k]}, a_S = {aS[k]}), mean {d.mean():.4f}")
    best_ratio_pos = b["S"] > 0.2
    best = b["v_ages"].mean() / VAR
    best_ratio = (b["v_ages"][best_ratio_pos] / b["Mp"][best_ratio_pos] ** 2).mean() / \
        (b["y"][best_ratio_pos] / b["Mp"][best_ratio_pos]).var()
    best_cells = [b["v_ages"][c(b)].mean() * c(b).mean() / VAR for c in CONFIGS.values()]
    print(f"  best possible: left {best:.3%};  per configuration " + ", ".join(f"{v:.3%}" for v in best_cells)
          + f";  scale-free {best_ratio:.2%}")
    for label, fn in (("values only (printed)", printed_values), ("with the ages (printed)", printed_ages),
                      ("cand_mech mech5", lambda *a: np.asarray(MECH5(dict(Mp=a[0], S=a[1], aMp=a[2], aS=a[3])), float))):
        left, cells, ratio = scores(fn(Mp, S, aM, aS), b)
        summary[name, label] = (left, ratio)
        print(f"  {label:24s} left {left:.3%};  per configuration (new max, new runner-up, after, before) "
              + ", ".join(f"{v:.3%}" for v in cells) + f" (sum {sum(cells):.3%});  scale-free {ratio:.2%}")
    summary[name, "best"] = (best, best_ratio)

print("\n== 2: every possible pair of ages off the diagonal (a_M = 1..9, a_S = 0..9, a_S != a_M) ==")
bad = [(am, a_s) for am in range(1, 10) for a_s in range(10) if a_s != am and (a_s <= 1) != (a_s <= 1 and a_s < am)]
print(f"  pairs where [a_S <= 1] and [a_S <= 1 and a_S < a_M] differ: {bad}")

print("\n== 5: arithmetic quoted in formula.md ==")
g = lambda e: cosd(42.75 * (e - 2.84))
for s in ("seed 2", "seed 5"):
    v, a, bst = summary[s, "values only (printed)"], summary[s, "with the ages (printed)"], summary[s, "best"]
    print(f"  {s}: share of the gap (values only -> best) closed: {(v[0] - a[0]) / (v[0] - bst[0]):.1%};  "
          f"scale-free {(v[1] - a[1]) / (v[1] - bst[1]):.1%}")
print(f"  cos(42.75 (1 - 2.84)) = {g(1):.4f};  1.59 (1 - 0.20) = {1.59 * 0.8:.4f};  1.59 (1 - cos) = {1.59 * (1 - g(1)):.4f}")
print(f"  3 - (78.8 - 71.8)/42.75 = {3 - 7 / 42.75:.4f};  3 - (78.75 - 71.83)/42.75 = {3 - 6.92 / 42.75:.4f};  "
      f"interpolating 42.75 -> 78.75 deg at 71.83: e = {2 + (71.83 - 42.75) / 36:.4f}")
print(f"  360 / 42.75 = {360 / 42.75:.3f};  1.59 / 5.04 = {1.59 / 5.04:.4f};  2 * 0.9509 * 2.340 = {2 * 0.9509 * 2.340:.3f};  "
      f"4.27 / 4.95 = {4.27 / 4.95:.3f}")
print("  (1 + cos(42.75 (e - 2.84))) / 2 for e = 1..7: " + " ".join(f"{(1 + g(e)) / 2:.3f}" for e in range(1, 8)))
print("  formula's coefficient of S+ by e = 1..9 from the printed numbers:")
print("    a_new >= 2 and 'before, a_M = 1':  " + " ".join(f"{5.04 + 1.59 * g(e) + 1.17 * (e == 1):.2f}" for e in range(1, 10)))
print("    a_S = 0 and 'after, a_S = 1':      " + " ".join(f"{5.04 + 1.59 * g(e) + 1.17 * (e == 1) - 1.17:.2f}" for e in range(1, 10)))
print("    diagonal (of M_(t-1)+):            " + " ".join(f"{5.65 + 1.59 * g(e):.2f}" for e in range(1, 10)))
ts = np.arange(2, 10)
print(f"  exact shares (t uniform on 2..9): new maximum {np.mean(1 / (ts + 1)):.4f}, a_S = 0 {np.mean(1 / (ts + 1)):.4f}, "
      f"after (a_S < a_M) 0.5000, before {0.5 - np.mean(1 / (ts + 1)):.4f}")

# section 7 table: shares and sums from check_R.txt
rows = {}
for line in (FORMULA / "check_R.txt").read_text(encoding="utf-8").splitlines():
    mt = re.match(r"\s+(runner-up after|runner-up before|x_t new runner-up|x_t new maximum).*?(Mp\+|S\+|R\+)\s+(.*)$", line)
    if mt:
        rows[mt.group(1), mt.group(2)] = np.array([float(v) for v in mt.group(3).split()])
for grp in ("runner-up after", "runner-up before"):
    S_, R_ = rows[grp, "S+"], rows[grp, "R+"]
    print(f"  check_R {grp}, a_new >= 2: share S/(S+R) " + " ".join(f"{v:.3f}" for v in S_ / (S_ + R_))
          + ";  sum S+R " + " ".join(f"{v:.2f}" for v in S_ + R_))

# seed 2 against seed 5 in eval_candidates.txt
txt = (FORMULA / "eval_candidates.txt").read_text(encoding="utf-8")
blocks = re.findall(r"\n(cand_\w+ / [^\n]+)\n\s+bench \(seed 2\):[^\n]*left ([\d.]+)%;  ratio ([\d.]+)%\n"
                    r"\s+fresh \(seed 5\):[^\n]*left ([\d.]+)%;  ratio ([\d.]+)%", txt)
arr = np.array([[float(v) for v in bl[1:]] for bl in blocks])
dl, dr = arr[:, 0] - arr[:, 2], arr[:, 1] - arr[:, 3]
o2, o5 = np.argsort(arr[:, 0], kind="stable"), np.argsort(arr[:, 2], kind="stable")
print(f"  eval_candidates.txt: {len(blocks)} formulas; seed 2 minus seed 5: variance left {dl.min():+.2f} to {dl.max():+.2f} points, "
      f"scale-free {dr.min():+.2f} to {dr.max():+.2f};  same order on both sets: {bool(np.array_equal(o2, o5))}")
