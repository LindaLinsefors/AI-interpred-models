"""Juniper, 2026-12-30 (units brainstorm, round 3). Why does neuron 5's threshold equal what an empty place counts for?

Write E for the score difference, at the next step and with a zero next input, between the place of the current
input (age 1 then) and the newest place (age 0 then), leaving neuron 5's own contribution out:
    E = (U[8] - U[9]) . h_(t+1)   without the column of neuron 5,   h_(t+1) = ReLU(W h_t).
The entry rule needs two things:
  (i)  neuron 5's pre-activation at step t+1 is  k (g x_t - E)  for some k, with g = the newest input's score per
       unit of input against old places (about 62): it fires exactly when the input's score as newest exceeds the score
       its place would inherit;
  (ii) its pulse then adds back the missing score: k (U[8,5] - U[9,5]) = 1.
Test (i) as a statement about reading vectors.  On the 13 non-pulse neurons and neuron 4, with every non-pulse neuron
on at step t+1 and the pulse neurons off:   b = (U[8, N] - U[9, N]) W[N, :]   reads E from h_t.
Guess before running: W[5, :] is close to  -k b + m (reading vector of the echo)  with k near 0.29; measured on real
states (x_t below S) the fit of neuron 5's pre-activation on (x_t, E) has R2 above 0.95, coefficient on E near -0.29
and on x_t near 18.
Output: juniper_17_why_rule1.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, sample, step, w

out = []
P = out.append
N = [n for n in range(16) if n not in (4, 5, 9)]

# measured on real states
n = 60_000
X = sample(n, seed=1245)
h = np.zeros((n, 16))
recs = []
for t in range(9):
    if t >= 3:
        hist = X[:, :t]
        srt = np.sort(hist, 1)[:, ::-1]
        M, S = srt[:, 0], srt[:, 1]
        xt = X[:, t]
        ht = step(h, xt)
        pre5 = ht @ W[5]                                   # neuron 5's pre-activation at t+1 for a zero next input
        h1 = step(ht, np.zeros(n))
        h1no5 = h1.copy(); h1no5[:, 5] = 0
        E = h1no5 @ (U[8] - U[9])
        ok = (S > 0.2 * M) & (xt < S)
        recs.append(np.c_[pre5, xt, E, M, ht[:, 4], h1[:, 9]][ok])
    h = step(h, X[:, t])
R = np.concatenate(recs)
pre5, xt, E, M, h4, h9 = R.T
A = np.c_[xt, E]
coef, *_ = np.linalg.lstsq(A, pre5, rcond=None)
res = pre5 - A @ coef
P(f"{len(R)} steps with x_t below S (S > 0.2 M).  Fit of neuron 5's pre-activation at t+1 on x_t and E:")
P(f"   pre_5 = {coef[0]:.2f} x_t {coef[1]:+.4f} E;   R2 {1 - res.var() / pre5.var():.4f};   sd of the residual {res.std():.2f} "
  f"(sd of pre_5 {pre5.std():.2f});  in input units {res.std() / coef[0]:.3f} (median M = {np.median(M):.2f})")
k = -coef[1]
P(f"   so k = {k:.4f}, g = coefficient on x_t / k = {coef[0] / k:.1f} score units per unit of input")
P(f"   (ii): k (U[8,5] - U[9,5]) = {k * (U[8, 5] - U[9, 5]):.3f}   (1 would make the remembered value follow the input exactly)")
quiet = (h4 == 0) & (h9 == 0)
A2 = A[quiet]
c2, *_ = np.linalg.lstsq(A2, pre5[quiet], rcond=None)
r2 = pre5[quiet] - A2 @ c2
P(f"   steps where neuron 4 did not fire at t and neuron 9 not at t+1 ({quiet.sum()}): pre_5 = {c2[0]:.2f} x_t {c2[1]:+.4f} E; "
  f"R2 {1 - r2.var() / pre5[quiet].var():.4f}; residual in input units {r2.std() / c2[0]:.3f}")
P("")

# as reading vectors
b = np.zeros(16)
b[:] = (U[8, N] - U[9, N]) @ W[N, :]
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD   # noqa: E402
from modes import LEFT   # noqa: E402
le = np.zeros(16); le[ORD] = np.real(LEFT["echo"])
# metric: second moments of real states h_t (t >= 2)
Xm = sample(50_000, seed=1246)
hh = np.zeros((len(Xm), 16)); Hs = []
for t in range(10):
    hh = step(hh, Xm[:, t])
    if t >= 2:
        Hs.append(hh)
H = np.concatenate(Hs)
C = H.T @ H / len(H)


def fitvec(target, basis):
    G = basis @ C @ basis.T
    c = np.linalg.lstsq(G, basis @ C @ target, rcond=None)[0]
    r = target - c @ basis
    return c, 1 - (r @ C @ r) / (target @ C @ target)


e5 = np.eye(16)[5]; e4 = np.eye(16)[4]; e9 = np.eye(16)[9]
for basis, names in ((np.array([b, le]), ["b", "echo reading"]),
                     (np.array([b, le, e4, e5, e9]), ["b", "echo reading", "h_4", "h_5", "h_9"])):
    c, r2 = fitvec(W[5], basis)
    P("W[5] as a combination of " + ", ".join(names) + ": " + "  ".join(f"{nm} {v:+.3f}" for nm, v in zip(names, c))
      + f";  share of neuron 5's pre-activation (second moment over real states) explained {r2:.3f}")
c, r2 = fitvec(W[5], np.array([le]))
P(f"   echo reading alone: {r2:.3f}")
c, r2 = fitvec(W[5], np.array([b]))
P(f"   b alone: {r2:.3f}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_17_why_rule1.txt").write_text(txt + "\n", encoding="utf-8")
