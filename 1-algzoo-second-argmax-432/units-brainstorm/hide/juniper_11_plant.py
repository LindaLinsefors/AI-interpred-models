"""Juniper, 2026-12-30 (units brainstorm). Functional test: write a chosen remembered value into one slot.

If 'the remembered value of the input that arrived a steps ago' is a unit the network carries, then changing only that
reading of the state should (1) change that input's claimed value by the chosen amount and little else,
(2) stay put while later low inputs arrive, (3) make the network name that input when the value is set above the
runner-up's.

Set-up: 10-step sequences; after step 5 (six inputs read) pick an old input x_s that is at least two steps old and is
neither the maximum nor the runner-up.  Change the eight satellite neurons (0, 3, 10..15) by
    delta = G^-1 ( g D (e_a - 1/8) ),   G[a, n] = U[9 - a, n] for ages a = 2..9,   g = 60 score units per input unit,
i.e. raise the satellites' vote for that input by g D and lower their votes for the other seven old ages by g D / 8
(a pattern with zero sum, so that the newest input's score does not move).  D is chosen so that the input's claimed
value should become   target = S + 0.5 (L4 - S)   (half way between the runner-up and neuron 4's threshold).
Later inputs x_6..x_9 are replaced by -|normal| (all negative, so they are forgotten).
Arms: 'plant above' (target as above), 'plant below' (target = half way between its old claimed value and S),
'nothing'.
Predictions written before running:
  plant above: claimed value right after planting within 0.05 M of target; still within 0.1 M of target three steps
  later; the network names x_s at the end in more than 80% of sequences;  plant below and nothing: under 5%.
Output: juniper_11_plant.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, levels, sample, step

SAT = [0, 3, 10, 11, 12, 13, 14, 15]
G = np.array([U[9 - a, SAT] for a in range(2, 10)])
Ginv = np.linalg.inv(G)
g = 60.0
n = 30_000
T0 = 5
X = sample(n, seed=1240)
rng = np.random.default_rng(1241)
X[:, T0 + 1:] = -np.abs(rng.standard_normal((n, 9 - T0)))

h = np.zeros((n, 16))
for t in range(T0 + 1):
    h = step(h, X[:, t])
hist = X[:, :T0 + 1]
order = np.argsort(-hist, 1)
M = np.take_along_axis(hist, order[:, :1], 1)[:, 0]
S = np.take_along_axis(hist, order[:, 1:2], 1)[:, 0]
# candidate slots: inputs 0..T0-2 (current age >= 2), not max, not runner-up
cand = np.ones((n, T0 - 1), bool)
for j in range(2):
    oj = order[:, j]
    cand[np.arange(n)[oj < T0 - 1], oj[oj < T0 - 1]] = False
pick = np.array([rng.choice(np.flatnonzero(c)) if c.any() else -1 for c in cand])
lv = levels(h, n_old=T0 + 1)
C = lv["C"][:, ::-1]                                   # column s = input s (for the next input)
ok = (pick >= 0) & (S > 0.2 * M) & np.isfinite(lv["xstar"]) & ((lv["L4"] - S) > 0.15 * M)
idx = np.flatnonzero(ok)
s_ = pick[idx]
age_now = T0 - s_                                      # current age of the chosen input (2..5)
c_old = C[idx, s_]
keep = np.isfinite(c_old)
idx, s_, age_now, c_old = idx[keep], s_[keep], age_now[keep], c_old[keep]
Mi, Si, L4i = M[idx], S[idx], lv["L4"][idx]

out = []
P = out.append
P(f"{len(idx)} sequences (S > 0.2 M, L4 - S > 0.15 M, a third-or-lower input at least two steps old exists).")
P("units of M.  'claimed' = claimed value of the chosen input;  xstar = value above which the next input is named")


def q(v):
    v = v[np.isfinite(v)]
    return f"{np.median(v):6.3f} [{np.quantile(v, 0.1):6.3f}, {np.quantile(v, 0.9):6.3f}]"


for arm in ("plant above", "plant below", "nothing"):
    if arm == "plant above":
        target = Si + 0.5 * (L4i - Si)
    elif arm == "plant below":
        target = c_old + 0.5 * (Si - c_old)
    else:
        target = c_old.copy()
    D = (target - c_old) * 8 / 7                         # so that the chosen slot rises by (target - c_old) against the rest
    pat = -np.ones((len(idx), 8)) / 8
    pat[np.arange(len(idx)), age_now - 2] += 1
    delta = (g * D)[:, None] * pat @ Ginv.T
    hp = h[idx].copy()
    hp[:, SAT] += delta
    neg = (hp[:, SAT] < 0).any(1)
    hp = np.maximum(hp, 0)
    P(f"--- {arm}: target - S = {q((target - Si) / Mi)};  sequences in which a satellite neuron had to be clipped at 0: {neg.mean():.3f}")
    lv1 = levels(hp, n_old=T0 + 1)
    c1 = lv1["C"][:, ::-1][np.arange(len(idx)), s_]
    P(f"    right after:   claimed - target {q((c1 - target) / Mi)}   (no value {np.isnan(c1).mean():.3f});"
      f"  xstar - target {q((lv1['xstar'] - target) / Mi)};  xstar - S {q((lv1['xstar'] - Si) / Mi)}")
    others = np.delete(lv1["C"][:, ::-1], [], axis=1)
    hh = hp
    for k, t in enumerate(range(T0 + 1, 10)):
        hh = step(hh, X[idx, t])
        if t < 9:
            lvk = levels(hh, n_old=t + 1)
            ck = lvk["C"][:, ::-1][np.arange(len(idx)), s_]
            P(f"    {k + 1} step(s) later: claimed - target {q((ck - target) / Mi)}   (no value {np.isnan(ck).mean():.3f});"
              f"  xstar - target {q((lvk['xstar'] - target) / Mi)}")
    ans = (hh @ U.T).argmax(1)
    truth = np.argsort(X[idx], 1)[:, -2]
    P(f"    final answer: names the chosen input {np.mean(ans == s_):.3f};  names the true runner-up {np.mean(ans == truth):.3f};"
      f"  names the maximum {np.mean(ans == order[idx, 0]):.3f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_11_plant.txt").write_text(txt + "\n", encoding="utf-8")
