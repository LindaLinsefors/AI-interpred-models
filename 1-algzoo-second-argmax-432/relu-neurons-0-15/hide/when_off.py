"""Juniper, 2026-12-15. Neurons 0 and 15: when is each one off, and what does its pre-activation read?

Linda asked (12-14) about the role of the ReLU thresholds of the non-pulse neurons other than the comparators. Runner's
relu-identity/relu_identity.txt: of those nine, only neuron 0 (0.953 -> 0.764) and neuron 15 (-> 0.881) lose much when
their ReLU is replaced by the identity.

Already known (mechanistic-report, hide/notes/r1_A_census.md, integration_round1.md; not new here):
  neuron 0 is off at t iff a new positive maximum arrived at t-2 and none at t-1 (99.6% of steps); it is pushed below zero
  by the pulses of neurons 5 and 9 (-0.913 h5, -1.424 h9); neuron 15 is off "broadly" at maximum ages 2..5 with no simple
  rule in the ages (a lookup on the two ages and S/M gets 83%, always-on baseline 74%).  The census left open: "What
  variables determine the gates of units 3 and 15?" and "Which logit or mode do they [the clips] correct?"

PREDICTIONS, written before the first run (2026-12-15 15:05):
  P1. Neuron 0: off in > 99% of states with a_M = 2 (maximum positive, a_M = age of the maximum at the current step) and
      < 2% otherwise (t >= 2).  Its pre-activation there is linear in the two pulses: slope -0.913 on h5, -1.424 on h9
      (the weights), so the clipped amount grows with the size of the new maximum's rise.
  P2. Neuron 15 follows the clock: pre-activation ~ M [c0 + A cos(42.75 deg (a_M - phi)) (1 - c S/M) + ...], lowest at
      a_M = 3-4.  So at a_M in {3, 4} it is off in > 80% of states with S+/M < 0.3 and in < 30% of states with S+/M > 0.8.
  P3. For neuron 15 the clock's part of the previous state is the largest source of the pre-activation's variance
      (share > 0.5); for neuron 0 the pulse neurons are (share > 0.5).

Output: ../when_off.txt.   Run: python -B when_off.py   (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, run, sample, w                     # noqa: E402
import modes as md                                                # noqa: E402

N = 400_000
X = sample(N, seed=1232)
H, Z = run(X, return_pre=True)                                     # (N, 10, 16) states and pre-activations
out = [f"N(0,1), {N} sequences, seed 1232.  a_M, a_S = ages of the maximum and runner-up of x_0..x_t at step t.", ""]

# running maximum, runner-up and their ages at every step
M = np.zeros((N, 10)); S = np.full((N, 10), -np.inf); aM = np.zeros((N, 10), int); aS = np.full((N, 10), -1)
for t in range(10):
    o = np.argsort(X[:, :t + 1], 1)
    M[:, t] = X[np.arange(N), o[:, -1]]; aM[:, t] = t - o[:, -1]
    if t:
        S[:, t] = X[np.arange(N), o[:, -2]]; aS[:, t] = t - o[:, -2]
Sp = np.maximum(S, 0)

# projectors on the parts of the previous state (16 x 16, sum = identity)
PROJ = {}
for k in md.NAMES:
    P = np.zeros((16, 16), complex)
    P[np.ix_(ORD, ORD)] = np.outer(md.RIGHT[k], md.LEFT[k])
    PROJ[k] = (2 if md.IS_COMPLEX[k] else 1) * P.real
for p in (4, 5, 9):
    PROJ[f"neuron {p}"] = np.zeros((16, 16)); PROJ[f"neuron {p}"][p, p] = 1
assert np.allclose(sum(PROJ.values()), np.eye(16), atol=1e-8)
GROUPS = {"level": ["level"], "runner": ["runner"], "clock": ["clock"], "tape (h2, alt, h3, short)": ["h2", "alt", "h3", "short"],
          "transient": ["trans"], "echo": ["echo"], "neuron 4": ["neuron 4"], "neuron 5": ["neuron 5"], "neuron 9": ["neuron 9"]}

tt = np.arange(10)[None, :].repeat(N, 0)
for n in (0, 15):
    off = Z[:, :, n] <= 0
    out.append(f"===== neuron {n}:  input weight {w[n]:+.3f}")
    out.append("share of states off, by step t = 0..9:  " + " ".join(f"{off[:, t].mean():.3f}" for t in range(10)))
    pos = (M > 0) & (tt >= 2)
    out.append("share off by a_M = 0..9 (t >= 2, M_t > 0): " + " ".join(f"{off[pos & (aM == a)].mean():.3f}" for a in range(10)))
    out.append("share off by a_M (rows 0..9) and a_S (columns 0..9), t >= 2, S_t > 0   (blank: fewer than 300 states)")
    sel = (S > 0) & (tt >= 2)
    for a in range(10):
        row = []
        for b in range(10):
            m_ = sel & (aM == a) & (aS == b)
            row.append(f"{off[m_].mean():5.2f}" if m_.sum() >= 300 else "     ")
        out.append(f"   a_M={a}: " + " ".join(row))
    out.append("share off by a_M (rows) and step t (columns 2..9), M_t > 0")
    for a in range(10):
        row = []
        for t in range(2, 10):
            m_ = (M[:, t] > 0) & (aM[:, t] == a)
            row.append(f"{off[m_, t].mean():5.2f}" if m_.sum() >= 300 else "     ")
        out.append(f"   a_M={a}: " + " ".join(row))
    out.append("share off by a_M (rows 1..6) and S+/M in [0, .2), [.2, .4), [.4, .6), [.6, .8), [.8, 1]; t >= 2, M_t > 0")
    r = Sp / np.where(M > 0, M, 1)
    for a in range(1, 7):
        row = [f"{off[pos & (aM == a) & (r >= lo) & (r < lo + 0.2 + (lo > 0.7) * 0.01)].mean():5.2f}" for lo in (0, .2, .4, .6, .8)]
        out.append(f"   a_M={a}: " + " ".join(row))

    # what the pre-activation reads: pre_t[n] = w_n x_t + sum_m W[n, m] h_(t-1)[m]
    Hp = H[:, :-1].reshape(-1, 16); pre = Z[:, 1:, n].reshape(-1); x = X[:, 1:].reshape(-1)
    use = (M[:, :-1].reshape(-1) > 0)                                 # previous state has a positive maximum
    Hp, pre, x = Hp[use], pre[use], x[use]
    assert np.allclose(pre, w[n] * x + Hp @ W[n], atol=1e-8)
    var = pre.var()
    out.append("share of the pre-activation's variance by source, Cov(term, pre) / Var(pre)  (steps 1..9, previous maximum > 0)")
    out.append(f"   the input x_t: {np.cov(w[n] * x, pre)[0, 1] / var:+.3f}")
    for g, ks in GROUPS.items():
        term = Hp @ (sum(PROJ[k] for k in ks).T @ W[n])
        out.append(f"   {g:26s}: {np.cov(term, pre)[0, 1] / var:+.3f}    rms of the term {np.sqrt((term ** 2).mean()):6.2f}")
    out.append("the same by single neuron of the previous state (W[n, m] h[m]): share of variance | mean when off | mean when on")
    o_ = pre <= 0
    for m_ in range(16):
        term = W[n, m_] * Hp[:, m_]
        out.append(f"   neuron {m_:2d} (weight {W[n, m_]:+.2f}): {np.cov(term, pre)[0, 1] / var:+.3f} | {term[o_].mean():+7.2f} | {term[~o_].mean():+7.2f}")
    out.append(f"   pre-activation: mean when off {pre[o_].mean():+.2f} (median {np.median(pre[o_]):+.2f}), mean when on {pre[~o_].mean():+.2f}; off in {o_.mean():.3f}")
    out.append("")

# the impulse x = (1, 0, ..., 0) and an overtaking (0.5 at step 0, then 1 at step 3)
for name, xs in (("x = (1, 0, ..., 0)", [1] + [0] * 9), ("x = (0.5, 0, 0, 1, 0, ..., 0)", [0.5, 0, 0, 1] + [0] * 6),
                 ("x = (1, 0, 0, 0.6, 0, ..., 0)", [1, 0, 0, 0.6] + [0] * 6)):
    _, z = run(np.array([xs], float), return_pre=True)
    out.append(f"{name}: pre-activation at t = 0..9")
    for n in (0, 15):
        out.append(f"   neuron {n:2d}: " + " ".join(f"{v:7.2f}" for v in z[0, :, n]))
(HERE.parent / "when_off.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
