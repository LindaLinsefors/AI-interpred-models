"""Runner, 2026-12-30 (units brainstorm). The same ledger read as scores: which source puts the runner-up on top?

Score of the runner-up's entry minus the entry of X (maximum; third largest; newest input), in units of M, by source and by
whose pulse it was.  Sources as in runner_slots6.py; the inputs' direct patterns are added to the comparators' part (a
switched-off comparator writes |w_n|(x - theta_n), whose x part cancels the echo of x).
Quiet final states.  Split by how the runner-up got there and by the order of the two.
Output: runner_slots7.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, U, W, o, w                                  # noqa: E402
from common import sample                                                # noqa: E402

N = 300_000
X = sample(N, seed=1233); R = np.arange(N)
Us = U[::-1]                                                              # row = age
h = np.zeros((N, 16)); C = np.isin(o, [1, 6, 7, 8])
# parts by source; pulses kept per causing input (10 of them) as score vectors are linear: store states per cause
P5 = np.zeros((10, N, 13), np.float32); P4 = np.zeros((10, N, 13), np.float32)
rest = {s: np.zeros((N, 13)) for s in ("n9", "comp+input", "wave")}
M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1); ever = np.zeros((N, 10), bool)
AT = A.T.astype(np.float32)
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    clip = np.maximum(-pre, 0)[:, o]
    for c in range(t):
        P5[c] = P5[c] @ AT; P4[c] = P4[c] @ AT
    if t >= 1:
        P4[t - 1] += (h[:, [4]] * W[o, 4]).astype(np.float32)
    if t >= 1:                                   # neuron 5 at step 0 (tiny, from w_5 x_0) is booked on x_0
        P5[max(t - 2, 0)] += (h[:, [5]] * W[o, 5]).astype(np.float32)
    rest["n9"] = rest["n9"] @ A.T + h[:, [9]] * W[o, 9]
    rest["comp+input"] = rest["comp+input"] @ A.T + clip * C + X[:, t, None] * w[o]
    rest["wave"] = rest["wave"] @ A.T + clip * ~C
    h = np.maximum(pre, 0)
    x = X[:, t]; newM = x > M; newS = ~newM & (x > S)
    S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, t, pS))
    M = np.where(newM, x, M); pM = np.where(newM, t, pM); ever[:, t] = newM
direct = h[:, [4, 5, 9]] @ Us[:, [4, 5, 9]].T
tot = h @ Us.T
chk = (P5.sum(0) + P4.sum(0) + sum(rest.values())) @ Us[:, o].T + direct
assert np.allclose(chk, tot, atol=1e-2), np.abs(chk - tot).max()
quiet = (S > 0) & (9 - pM >= 2) & (9 - pS >= 2)
was = quiet & ever[R, pS]; came = quiet & ~ever[R, pS]
pT = np.argsort(X, 1)[:, -3]
UoT = Us[:, o].T
sc = {k: v @ UoT for k, v in rest.items()}; sc["direct 4,5,9"] = direct
out = [f"{N:,} sequences, seed 1233; quiet final states {quiet.sum():,}: came second {came.sum():,}, was overtaken {was.sum():,}",
       "score(runner-up) - score(X), units of M: mean (sd)", ""]
cols = ["n5: S's own", "n5: X's own", "n5: others", "n4: S's own", "n4: X's own", "n4: others", "n9", "comp+input", "wave", "direct 4,5,9", "all"]
out.append(f"{'':44s}" + "".join(f"{c:>14s}" for c in cols))


def line(lab, k, p):
    idx = np.flatnonzero(k); a, b = 9 - pS[idx], 9 - p[idx]; m = M[idx]
    def marg(V):
        return ((V * (UoT.T[a] - UoT.T[b])).sum(1)) / m
    v = {"n5: S's own": marg(P5[pS[idx], idx]), "n5: X's own": marg(P5[p[idx], idx]), "n4: S's own": marg(P4[pS[idx], idx]),
         "n4: X's own": marg(P4[p[idx], idx])}
    v["n5: others"] = marg(P5[:, idx].sum(0)) - v["n5: S's own"] - v["n5: X's own"]
    v["n4: others"] = marg(P4[:, idx].sum(0)) - v["n4: S's own"] - v["n4: X's own"]
    for s, V in sc.items():
        v[s] = (V[idx, a] - V[idx, b]) / m
    v["all"] = (tot[idx, a] - tot[idx, b]) / m
    out.append(f"{lab:44s}" + "".join(f"{v[c].mean():+7.1f} ({v[c].std():4.1f})" for c in cols))


old = 9 - pM > 9 - pS                                                      # maximum older than the runner-up
line("X = maximum; came second (maximum older)", came & old, pM)
line("X = maximum; was overtaken", was, pM)
line("X = third; came second", came, pT)
line("X = third; was overtaken", was, pT)
rng = np.random.default_rng(1); q = rng.integers(0, 8, N)
small = quiet & (q != pM) & (q != pS) & (X[R, q] < 0.3 * S)
line("X = random small input (< 0.3 S); came second", small & came, q)
line("X = random small input (< 0.3 S); was overtaken", small & was, q)
nine = np.full(N, 9)
line("X = newest input; quiet", quiet, nine)
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots7.txt").write_text(txt + "\n", encoding="utf-8")
