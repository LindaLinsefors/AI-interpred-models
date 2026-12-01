"""Reader's checks of mode-runner/formula.md (review, 2026-11-25).

1. Worked examples: the formula of section 1, coded as a reader would apply it by hand from the printed text
   (rounded numbers), against cand_mech.mech5 (the agent's code); also the network's own zeta for the example.
2. Simplifications of the printed text: off the diagonal [a_S <= 1 and a_S < a_M] = [a_S <= 1]; the condition
   a_S = a_M of the values-only formula is the same as S_t = M_(t-1); a_new = min(a_S, a_M) on the diagonal.
3. Largest difference of the printed (rounded) formula from cand_mech's mech5 over the whole bench.
4. Best possible function of the two values (bench groups resampled given M_(t-1), S_t).
5. Section 5.4 split: e with a phase but no diagonal terms, and the signed difference with the diagonal terms.
6. Does VS Code's KaTeX have a double-struck digit 1 (\\mathbb 1)?

Run:  python -B check_reader.py > check_reader.txt
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # formula/: fdata, cand_mech
sys.path.insert(0, str(HERE.parent.parent))    # hide/: runner_given_four
from fdata import VAR_Y, bench, data, lack     # noqa: E402
from runner_given_four import y_final          # noqa: E402
import cand_mech                               # noqa: E402

MECH5 = cand_mech.FORMULAS[next(iter(cand_mech.FORMULAS))][1]


# ---- 1. by hand, from section 1 as printed
def by_hand(Mp, S, aM, aS):
    Mp_, S_ = max(Mp, 0.0), max(S, 0.0)
    cosd = lambda deg: math.cos(math.radians(deg))
    if aS == aM:                                          # x_t is a new maximum
        return (5.65 + 1.59 * cosd(42.75 * (aM - 2.84))) * Mp_
    e, a_new = abs(aS - aM), min(aS, aM)
    y = 0.9735 ** max(a_new - 2, 0) * (1.93 * Mp_ + (5.04 + 1.59 * cosd(42.75 * (e - 2.84)) + 1.17 * (e == 1)) * S_)
    return y - 1.17 * ((aM == 1) * Mp_ + (aS <= 1 and aS < aM) * S_)


def quantities(x):
    """M_(t-1), S_t, their ages and t for one sequence x_0..x_t (all distinct)."""
    t = len(x) - 1
    i_M = int(np.argmax(x[:t]))
    order = np.argsort(x)[::-1]                          # positions of x_0..x_t, largest first
    i_S = int(order[1])
    return x[i_M], x[i_S], t - i_M, t - i_S, t


examples = {
    "runner-up after, e = 3, a_new = 2": [0.3, 1.5, -0.2, 0.1, 0.9, -0.5, 0.4],
    "x_t new maximum, a_M = 4": [0.2, 1.1, -0.4, 0.3, 0.5, 1.6],
    "x_t new runner-up under a 1-step-old maximum (both young steps, e = 1)": [0.6, -0.3, 0.2, 1.3, 0.8],
    "runner-up before, e = 3, a_new = 6 (decay 0.9735^4)": [1.2, 0.1, -0.6, 1.5, -0.2, 0.3, -1.0, 0.0, 0.4, -0.3],
}
print("1. worked examples: the printed formula by hand | cand_mech mech5 | the network's zeta for this sequence")
for name, x in examples.items():
    x = np.array(x)
    Mp, S, aM, aS, t = quantities(x)
    X = np.zeros((1, 10))
    X[0, 9 - t:] = x                                     # column c holds the input of age 9 - c
    hand = by_hand(Mp, S, aM, aS)
    mech = MECH5(dict(Mp=np.array([Mp]), S=np.array([S]), aMp=np.array([aM]), aS=np.array([aS])))[0]
    e = aM if aS == aM else abs(aS - aM)
    print(f"  {name}\n     t = {t}, M_(t-1) = {Mp}, a_M = {aM}, S_t = {S}, a_S = {aS}, e = {e}, min(a_S, a_M) = {min(aS, aM)}:"
          f"  by hand {hand:.3f} | mech5 {mech:.3f} | network {y_final(X)[0]:.3f}")

# ---- 2 and 3. on the bench
b = bench()
diag, off = b["aS"] == b["aMp"], b["aS"] != b["aMp"]
print("\n2. on the bench (200,000 states)")
print("   off the diagonal, [a_S <= 1 and a_S < a_M] == [a_S <= 1]:",
      bool(np.all(((b["aS"] <= 1) & (b["aS"] < b["aMp"]))[off] == (b["aS"] <= 1)[off])))
print("   a_S == a_M exactly when S_t == M_(t-1):", bool(np.all(diag == (b["S"] == b["Mp"]))))
print(f"   on the diagonal min(a_S, a_M) = a_M >= 1 in {np.mean(np.minimum(b['aS'], b['aMp'])[diag] >= 1):.0%} of states"
      " (the event, the arrival of x_t, is 0 steps ago)")
hand_v = np.array([by_hand(*q) for q in zip(b["Mp"], b["S"], b["aMp"], b["aS"])])
mech_v = MECH5({k: b[k] for k in ("Mp", "S", "aMp", "aS")})
dlt = np.abs(hand_v - mech_v)
print(f"\n3. printed (rounded) formula against cand_mech mech5 on the bench: largest |difference| {dlt.max():.4f}, "
      f"99th percentile {np.quantile(dlt, 0.99):.4f}; variance left {((b['v_ages'].mean() + lack(hand_v, b).mean()) / VAR_Y['normal']):.2%}")

print(f"\n4. best possible function of M_(t-1), S_t alone (bench, resampled given the two values): "
      f"{b['v_vals'].mean() / VAR_Y['normal']:.2%} left")

# ---- 5. which change of section 5.4, row 4, does the work: e (off the diagonal) or the diagonal terms?
P = lambda a: np.maximum(a, 0)
W = np.radians(42.75)


def design(q, model):
    dg = q["aS"] == q["aMp"]
    of, Mp, S = ~dg, P(q["Mp"]), P(q["S"])
    dl = (q["aS"] - q["aMp"]).astype(float)
    e = np.where(dg, q["aMp"], np.abs(dl)).astype(float)
    cols = [Mp * dg, Mp * of, S * of]
    if model in ("c", "c+diag"):
        cols += [S * of * np.cos(W * dl), S * of * np.sin(W * dl)]
    if model in ("d-diag", "d"):
        cols += [S * of * np.cos(W * e), S * of * np.sin(W * e)]
    if model in ("c+diag", "d"):
        cols += [Mp * dg * np.cos(W * e), Mp * dg * np.sin(W * e)]
    return np.column_stack(cols)


d = data(2_000_000, 1)
best = b["v_ages"].mean()
pos = b["S"] > 0.2
ratio_var = (b["y"][pos] / b["Mp"][pos]).var()
print("\n5. section 5.4, row 4 split (fit seed 1, 2,000,000 states; scored on the bench; then the scale-free measure)")
for model, label in (("c", "signed a_S - a_M with a phase, diagonal constant"),
                     ("c+diag", "signed a_S - a_M with a phase, diagonal cos/sin of a_M"),
                     ("d-diag", "e with a phase, diagonal constant"),
                     ("d", "e with a phase, diagonal cos/sin of a_M (row 4)")):
    X = design(d, model)
    coef = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    f = design(b, model) @ coef
    L = lack(f, b)
    print(f"   {label:58s} {X.shape[1]} numbers: {(best + L.mean()) / VAR_Y['normal']:.2%} left;  scale-free "
          f"{((b['v_ages'][pos] + L[pos]) / b['Mp'][pos] ** 2).mean() / ratio_var:.1%}")

# ---- 5b. section 4: "Negative parts and a constant gain 0.01 points" (values only, own coefficients on the diagonal)
def values_design(q, extra):
    dg = q["aS"] == q["aMp"]
    cols = [P(q["Mp"]) * dg, P(q["Mp"]) * ~dg, P(q["S"]) * ~dg]
    if extra:
        cols += [np.minimum(q["Mp"], 0) * dg, np.minimum(q["Mp"], 0) * ~dg, np.minimum(q["S"], 0) * ~dg, 1.0 * dg, 1.0 * ~dg]
    return np.column_stack(cols)


print("\n5b. values only, with and without the negative parts and a constant (fit seed 1, scored on the bench)")
for extra in (False, True):
    X = values_design(d, extra)
    coef = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    f = values_design(b, extra) @ coef
    print(f"   {'with' if extra else 'without'}: {X.shape[1]} numbers, {(best + lack(f, b).mean()) / VAR_Y['normal']:.2%} left;"
          f" coefficients {np.round(coef, 3)}")

# ---- 5c. section 7 calls T_t "the old runner-up": how often did T_t arrive after the event (so it is not the old one)?
from runner_pairs_ages import states    # noqa: E402
s = states(np.random.default_rng(21), 1_000_000, "normal")
aM, aS, aT = s["aMp"], s["aS"], s["top_age"][:, 2]
a_new = np.where(aS == aM, 0, np.minimum(aS, aM))      # steps since the event: 0 on the diagonal
print("\n5c. share of states in which T_t arrived after the event (age of T_t < min(a_S, a_M)), 1,000,000 states")
for name, g in (("runner-up after, a_new >= 2", (aS < aM) & (a_new >= 2)), ("runner-up before, a_new >= 2", (aS > aM) & (a_new >= 2)),
                ("x_t a new runner-up (a_S = 0)", aS == 0), ("x_t a new maximum", aS == aM)):
    print(f"   {name:32s} {np.mean(aT[g] < a_new[g]):.1%}")

# ---- 6. KaTeX of VS Code: metrics of the font that \mathbb uses
print("\n6. VS Code's KaTeX (markdown-math extension): is the digit 1 (code 49) in the metrics of AMS-Regular,"
      " the font of \\mathbb?")
root = Path.home() / "AppData" / "Local" / "Programs" / "Microsoft VS Code"
files = sorted(root.glob("*/resources/app/extensions/markdown-math/notebook-out/katex.js"))
files += sorted((Path.home() / ".vscode" / "extensions").glob("goessner.mdmath-*/node_modules/katex/dist/katex.js"))
for js in files:
    src = js.read_text(encoding="utf-8", errors="ignore")
    i = src.find('"AMS-Regular"')
    block = src[i:src.find('"Caligraphic-Regular"', i)]
    keys = set(re.findall(r'[{,\s"](\d+)"?\s*:\s*\[', block))
    print(f"   {js.parent.parent.name if 'mdmath' not in str(js) else 'mdmath extension'} ({js.parts[-7]}): "
          f"AMS-Regular has {len(keys)} characters; '1' (49) present: {'49' in keys}; 'A' (65) present: {'65' in keys}")
