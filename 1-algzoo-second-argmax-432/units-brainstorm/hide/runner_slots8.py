"""Runner, 2026-12-30 (units brainstorm). What do the thresholds read, in natural states?

For states at t = 4..8 (the next input is then compared), S > 0: each threshold theta_n (in units of M) split into the parts
of the state it reads: level, clock, tape (the eight slots), transient, echo, pulse neurons 4, 5, 9 directly.
Mean and sd over states of each part / M, and the sd of theta_n / M itself.  Then how well theta_n is given by
   level + clock;   level + clock + a constant times the tape's total;
and by the simple rule  theta_n = S + rho_n(e) (M - S)  with rho_n(e) = what neuron 4's pattern alone gives (no fit).
Output: runner_slots8.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import A, B, IS_COMPLEX, LEFT, RIGHT, SLOT, W, o, w    # noqa: E402
from common import sample                                                # noqa: E402

N = 200_000
X = sample(N, seed=1234); R = np.arange(N)
rng = np.random.default_rng(0); T = rng.integers(4, 9, N)
h = np.zeros((N, 16)); H = np.zeros((N, 16))
M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1)
mm = np.zeros((4, N))
for t in range(10):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    x = X[:, t]; newM = x > M; newS = ~newM & (x > S)
    S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, t, pS))
    M = np.where(newM, x, M); pM = np.where(newM, t, pM)
    k = T == t
    H[k] = h[k]; mm[:, k] = np.stack([M, S, t - pM, t - pS])[:, k]
Mv, Sv, aM, aS = mm
ok = Sv > 0
H, Mv, Sv, aM, aS = H[ok], Mv[ok], Sv[ok], aM[ok].astype(int), aS[ok].astype(int)
hN = H[:, o]
out = [f"{ok.sum():,} states, t = 4..8, S > 0.  Parts of each threshold in units of M: mean (sd)", ""]
names = ["level", "clock", "tape", "trans", "echo", "n4", "n5", "n9"]
out.append("threshold " + "".join(f"{n:>15s}" for n in names) + "          total")
# neuron 4's pattern alone: rho_n(e), e = 1..9
rho = {}
for n, sc in [(1, 1 / abs(w[1])), (6, 1 / abs(w[6])), (7, 1 / abs(w[7])), (8, 1 / abs(w[8])), (4, -1 / w[4])]:
    v = W[o, 4] * w[4]; r = [W[n, 4] * w[4] * sc]
    for _ in range(9):
        r.append(W[n, o] @ v * sc); v = A @ v
    rho[n] = np.array(r)                                                  # index e - 1
extra = ["", "theta_n / M against simple rules: rms error (sd of theta_n / M for comparison)",
         "threshold    sd     level+clock   + c*tape total   S + rho_n(e)(M - S), rho from neuron 4's pattern alone, no fit | same, maximum >= 1 old"]
for n, sc in [(1, 1 / abs(w[1])), (6, 1 / abs(w[6])), (7, 1 / abs(w[7])), (8, 1 / abs(w[8])), (4, -1 / w[4])]:
    P = {}
    for k in ("level", "clock", "trans", "echo"):
        z = hN @ LEFT[k]
        P[k] = (2 if IS_COMPLEX[k] else 1) * np.real(z * (W[n, o] @ RIGHT[k])) * sc
    tape = hN @ SLOT.T
    P["tape"] = tape @ (B.T @ W[n, o]) * sc
    for p in (4, 5, 9):
        P[f"n{p}"] = H[:, p] * W[n, p] * sc
    th = H @ W[n] * sc
    assert np.allclose(sum(P.values()), th, atol=1e-8)
    lab = f"theta_{n}"
    out.append(f"{lab:10s}" + "".join(f"{(P[k] / Mv).mean():+8.2f} ({(P[k] / Mv).std():4.2f})" for k in names)
               + f"{(th / Mv).mean():+8.2f} ({(th / Mv).std():4.2f})")
    y = th / Mv
    lc = (P["level"] + P["clock"]) / Mv
    e1 = y - lc
    tt = tape.sum(1) / Mv
    G = np.stack([np.ones_like(tt), tt], 1); c = np.linalg.lstsq(G, e1, rcond=None)[0]
    rule = (Sv + rho[n][aM] * (Mv - Sv)) / Mv                             # next input finds the maximum aM + 1 steps old
    extra.append(f"{lab:10s} {y.std():5.2f}   {np.sqrt(np.mean((e1 - e1.mean()) ** 2)):8.3f}   {np.sqrt(np.mean((e1 - G @ c) ** 2)):10.3f}"
                 f"      {np.sqrt(np.mean((y - rule) ** 2)):10.3f}  (mean {np.mean(y - rule):+.3f})"
                 f"      {np.sqrt(np.mean((y - rule)[aM >= 1] ** 2)):10.3f}")
out += extra
# where does the rule fail: by age of the runner-up relative to the maximum
out += ["", "rule S + rho_n(e)(M - S): rms error of theta_n / M by order of arrival",
        "              runner-up older (was overtaken)     runner-up younger (came second), by e_S = steps between them 1..7"]
for n, sc in [(1, 1 / abs(w[1])), (6, 1 / abs(w[6])), (7, 1 / abs(w[7])), (8, 1 / abs(w[8])), (4, -1 / w[4])]:
    y = H @ W[n] * sc / Mv; rule = (Sv + rho[n][aM] * (Mv - Sv)) / Mv; d = y - rule
    k = aS > aM
    out.append(f"  theta_{n}         {np.sqrt(np.mean(d[k] ** 2)):.3f}  (mean {d[k].mean():+.3f})             " +
               "  ".join(f"{np.sqrt(np.mean(d[(aM - aS) == g] ** 2)):.3f}" for g in range(1, 8)))
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots8.txt").write_text(txt + "\n", encoding="utf-8")
