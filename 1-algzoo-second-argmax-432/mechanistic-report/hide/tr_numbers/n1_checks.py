"""Reviewer (numbers against sources) for tape_v2.md: four small recomputations that decide between two sources.
 1. Constants quoted in section 2 (share of quiet final states, eigenvalues) and the factor between unit 5's pulse
    and the alt coordinate it writes (is the slope 19 of eq. 7 the slope of the pulse or of the alt coordinate?).
 2. Section 6.1: the tape one quiet step older, split by whether the position p_S - 1 is the maximum's own position
    (e39 pools both; t1_decoding/d6 leaves the second kind out).
 3. Section 3: contender transplant at t = 9 with all non-contenders redrawn (e40) and with the two newest inputs kept
    (tv_E), and what share of the changed answers are near ties.
Run: python -B hide/tr_numbers/n1_checks.py > hide/tr_numbers/n1_checks.txt"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scipy.stats import norm

from tape_common import *

# ---------------------------------------------------------------- 1. constants
x = sample(400_000, 3939)
st = prefix_stats(x, 9)
q = st["quiet"]
print(f"1. quiet final states: {q.sum()} of {len(x)} = {q.mean():.4f}")
for n in TAPE:
    print(f"   {n:6s} |lam| = {abs(LAM[n]):.4f}  angle = {np.degrees(np.angle(LAM[n])):.2f} deg")
k5 = np.array([LEFT[n] @ W[ORD, 5] for n in TAPE])
print("   k = l_m . W[o,5] (alt, short, h2, h3): " + ", ".join(f"{abs(v):.3f} at {np.degrees(np.angle(v)):.0f} deg" for v in k5))
print(f"   so a pulse u_5 changes the alt coordinate by {k5[0].real:.3f} u_5;  18.0 * {k5[0].real:.3f} = {18.0 * k5[0].real:.2f}")
# slope of unit 5's pulse in x_p on natural states: late input below the runner-up, pulse at p + 1, finite difference
H = run(x)
eps = 0.01
slopes = []
for p in range(2, 9):
    sp = prefix_stats(x, p)
    late = (sp["pM"] < p) & (sp["pS"] < p) & (sp["S"] > 0) & (x[:, p] > 0) & (H[:, p + 1, 5] > 0.3 * sp["M"])
    xx = x[late, : p + 2].copy(); xx[:, p] += eps
    slopes.append((run(xx)[:, p + 1, 5] - H[late, p + 1, 5]) / eps)
s_ = np.concatenate(slopes)
print(f"   d(unit 5's pulse at p+1)/d(x_p), inputs below the runner-up after which unit 5 fires (n = {len(s_)}): "
      f"median {np.median(s_):.2f}, 10%..90% {np.quantile(s_, .1):.2f}..{np.quantile(s_, .9):.2f}")

# ---------------------------------------------------------------- 2. tape one step older, split
h, pM, pS, M, S = H[q, 9], st["pM"][q], st["pS"][q], st["M"][q], st["S"][q]
c = tape_coords(h)
lam = np.array([LAM["alt"].real] + [LAM[n] for n in ("short", "h2", "h3")])
def aged(c, which):
    out = c.copy()
    if "alt" in which:
        out[:, 0] *= lam[0].real
    for j, n in enumerate(("short", "h2", "h3")):
        if n in which:
            z = (c[:, 1 + 2 * j] + 1j * c[:, 2 + 2 * j]) * lam[1 + j]
            out[:, 1 + 2 * j], out[:, 2 + 2 * j] = z.real, z.imag
    return out
ok = pS >= 1
onmax = ok & (pS - 1 == pM)
notmax = ok & ~onmax
print(f"\n2. tape coordinates times their eigenvalues; {len(h)} quiet final states, p_S - 1 exists in {ok.sum()} ({ok.mean():.3f}), "
      f"is the maximum's position in {onmax.sum()} ({onmax.sum() / ok.sum():.3f} of those)")
print("   modes changed       answer = p_S - 1:  all     p_S - 1 not the maximum    p_S - 1 is the maximum  | answer = maximum, all")
for which in (("alt", "short", "h2", "h3"), ("short",), ("h2",), ("h3",), ("alt",)):
    a = answer(set_tape(h, aged(c, which)))
    hit = a == pS - 1
    print(f"   {'+'.join(which):20s}   {hit[ok].mean():.3f}   {hit[notmax].mean():.3f}                      {hit[onmax].mean():.3f}"
          f"                   | {np.mean(a[ok] == pM[ok]):.3f}")

# ---------------------------------------------------------------- 3. contender transplant, newest two redrawn or kept
rng = np.random.default_rng(7)
x = sample(120_000, 4040)
x = x[prefix_stats(x, 9)["quiet"]]
N = len(x); ar = np.arange(N)
st = prefix_stats(x, 9); pM, pS, M, S, T3 = st["pM"], st["pS"], st["M"], st["S"], st["T3"]
h = run(x)[:, 9]; c0 = tape_coords(h) / M[:, None]; a0 = answer(h); tot = c0.var(0).sum()
tn = lambda hi: norm.ppf(rng.uniform(0, 1, np.shape(hi)) * norm.cdf(hi))
def contenders(y):
    out = np.zeros(y.shape, bool); top = np.full((len(y), 2), -np.inf)
    for p in range(10):
        out[:, p] = y[:, p] > 0.75 * np.maximum(top[:, 1], 0)
        top = -np.sort(-np.concatenate([top, y[:, [p]]], 1), 1)[:, :2]
    return out
cont = contenders(x)
assert cont[ar, pM].all() and cont[ar, pS].all()          # maximum and runner-up are always contenders
def contenders_kept(keep_newest):
    y = x.copy(); top = np.full((N, 2), -np.inf)
    for p in range(10):
        r = ~cont[:, p]
        if not (keep_newest and p >= 8):
            y[r, p] = tn(0.75 * np.maximum(top[r, 1], 0))
        top = -np.sort(-np.concatenate([top, y[:, [p]]], 1), 1)[:, :2]
    assert (contenders(y) == cont).all() and (y.max(1) == M).all()
    return y
gap = (S - np.maximum(T3, 0)) / M
bins = ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 9))
print(f"\n3. contender transplant at t = 9: {N} quiet final states, {cont.sum(1).mean():.2f} contenders per state, 4 redraws each;"
      f" the network's own accuracy {np.mean(a0 == pS):.3f}")
print("   share of states by (S - T+)/M: " + ", ".join(f"{lo}-{hi}: {np.mean((gap > lo) & (gap <= hi)):.3f}" for lo, hi in bins)
      + f";  (S - T)/M < 0.05 with T not clipped: {np.mean((S - T3) / M < 0.05):.3f}")
for keep in (False, True):
    cs, ch = [], []
    for _ in range(4):
        y = contenders_kept(keep); hy = run(y)[:, 9]
        cs.append(tape_coords(hy) / M[:, None]); ch.append(answer(swap_tape(h, hy)) != a0)
    ch = np.stack(ch); expl = 1 - np.stack(cs).var(0, ddof=1).sum(1).mean() / tot
    print(f"   newest two inputs {'kept' if keep else 'redrawn'}: explained {expl:.3f}, answers changed {ch.mean():.3f}")
    print("      rate by gap: " + ", ".join(f"{lo}-{hi}: {ch[:, (gap > lo) & (gap <= hi)].mean():.3f}" for lo, hi in bins))
    print("      share of all changed answers in that bin: "
          + ", ".join(f"{lo}-{hi}: {ch[:, (gap > lo) & (gap <= hi)].sum() / ch.sum():.3f}" for lo, hi in bins))
