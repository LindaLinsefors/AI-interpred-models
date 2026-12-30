"""Runner, 2026-12-30 (units brainstorm). Pulses only: every switched-off neuron is a closed door.

h = on * (W h + w x) exactly, so every state is a sum of patterns started by the three pulse neurons and by the inputs'
direct weights, each passed through the actual on/off doors.  A wiped comparator is then not a source but a door that closes
on the patterns of older pulses.  (Pulses are cut loose: what a pulse neuron passes on is booked under ITS firing.)
Question: what does one unit of neuron 4's pulse (x - theta_4 = 1), neuron 5's and neuron 9's do to the entry of its own
input, while that input (a) is still the maximum, (b) has been overtaken; and how much is left of the ledger's cancellation?
Output: runner_slots13.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import U, W, o, w                                     # noqa: E402
from common import sample                                                # noqa: E402

N = 300_000
X = sample(N, seed=1233); R = np.arange(N); f32 = np.float32
Us = U[::-1]; UoN = Us[:, o]
AT = W[np.ix_(o, o)].T.astype(f32)
h = np.zeros((N, 16))
P = {k: np.zeros((10, N, 13), f32) for k in ("n4", "n5", "n9", "x")}
M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1)
ever = np.zeros((N, 10), bool); over = np.full((N, 10), 99)               # step at which input i was overtaken as maximum
am = {k: np.zeros((N, 10)) for k in ("n4", "n5", "n9")}
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    on = pre[:, o] > 0
    for k in P:
        for c in range(t):
            P[k][c] = P[k][c] @ AT
    if t >= 1:
        P["n4"][t - 1] += (h[:, [4]] * W[o, 4]).astype(f32)
        P["n5"][max(t - 2, 0)] += (h[:, [5]] * W[o, 5]).astype(f32)
        P["n9"][max(t - 2, 0)] += (h[:, [9]] * W[o, 9]).astype(f32)
    P["x"][t] += (X[:, t, None] * w[o]).astype(f32)
    for k in P:
        for c in range(t + 1):
            P[k][c] *= on
    h = np.maximum(pre, 0)
    am["n4"][:, t] = h[:, 4]
    if t >= 1:
        am["n5"][:, t - 1] = h[:, 5]; am["n9"][:, t - 1] = h[:, 9]
    x = X[:, t]; newM = x > M; newS = ~newM & (x > S)
    k = newM & (pM >= 0); over[np.flatnonzero(k), pM[k]] = t
    S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, t, pS))
    M = np.where(newM, x, M); pM = np.where(newM, t, pM); ever[:, t] = newM
tot = h @ Us.T
chk = sum(P[k].sum(0) for k in P) @ UoN.T + h[:, [4, 5, 9]] @ Us[:, [4, 5, 9]].T
assert np.allclose(chk, tot, atol=3e-2), np.abs(chk - tot).max()
out = [f"{N:,} sequences, seed 1233", "",
       "(1) effect of a pulse on the entry of its OWN input at the last step, median (quartiles).  n4: per unit of x - theta_4; n5, n9: per unit of h",
       "    age | n4, still the maximum       n4, overtaken               | n5, still the maximum   n5, overtaken           n5, came second         | n9, still the maximum"]
q3 = lambda v: f"{np.median(v):+6.1f} ({np.quantile(v, .25):+6.1f} {np.quantile(v, .75):+6.1f})" if len(v) > 200 else " " * 24
for a in range(2, 10):
    p = 9 - a
    big4 = am["n4"][:, p] / w[4] > 0.2; big5 = am["n5"][:, p] > 1; big9 = am["n9"][:, p] > 0.3
    s4 = (P["n4"][p] * UoN[a]).sum(1) / np.maximum(am["n4"][:, p] / w[4], 1e-9)
    s5 = (P["n5"][p] * UoN[a]).sum(1) / np.maximum(am["n5"][:, p], 1e-9)
    s9 = (P["n9"][p] * UoN[a]).sum(1) / np.maximum(am["n9"][:, p], 1e-9)
    st = ever[:, p] & (pM == p); ov = ever[:, p] & (over[:, p] < 99); cs = ~ever[:, p]
    out.append(f"     {a}  | {q3(s4[big4 & st])}   {q3(s4[big4 & ov])}   | {q3(s5[big5 & st])}{q3(s5[big5 & ov])}{q3(s5[big5 & cs])}| {q3(s9[big9 & st])}")
quiet = (S > 0) & (9 - pM >= 2) & (9 - pS >= 2)
was = quiet & ever[R, pS]; came = quiet & ~ever[R, pS]; pT = np.argsort(X, 1)[:, -3]
cols = ["S's own n4", "S's own n5", "S's own n9", "X's own n4", "X's own n5", "X's own n9", "others n4", "others n5", "others n9", "inputs", "all"]
out += ["", "(2) score(runner-up) - score(X), quiet final states, units of M: mean (sd)", f"{'':42s}" + "".join(f"{c:>15s}" for c in cols)]


def line(lab, k, p):
    i = np.flatnonzero(k); D = UoN[9 - pS[i]] - UoN[9 - p[i]]; m = M[i]
    g = lambda V: (V * D).sum(1) / m
    v = {}
    for n in ("n4", "n5", "n9"):
        v[f"S's own {n}"] = g(P[n][pS[i], i]); v[f"X's own {n}"] = g(P[n][p[i], i])
        v[f"others {n}"] = g(P[n][:, i].sum(0)) - v[f"S's own {n}"] - v[f"X's own {n}"]
    v["inputs"] = g(P["x"][:, i].sum(0)); v["all"] = (tot[i, 9 - pS[i]] - tot[i, 9 - p[i]]) / m
    out.append(f"{lab:42s}" + "".join(f"{v[c].mean():+8.1f} ({v[c].std():4.1f})" for c in cols))


line("X = maximum; came second", came, pM); line("X = maximum; was overtaken", was, pM)
line("X = third; came second", came, pT); line("X = third; was overtaken", was, pT)
rng = np.random.default_rng(1); q = rng.integers(0, 8, N)
small = quiet & (q != pM) & (q != pS) & (X[R, q] < 0.3 * S)
line("X = small input; came second", small & came, q); line("X = small input; was overtaken", small & was, q)
line("X = newest input", quiet, np.full(N, 9))
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots13.txt").write_text(txt + "\n", encoding="utf-8")
