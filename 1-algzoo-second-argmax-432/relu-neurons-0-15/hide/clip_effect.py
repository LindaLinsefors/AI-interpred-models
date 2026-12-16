"""Juniper, 2026-12-15. Neurons 0 and 15: what does the ReLU's clip do to the scores and to the answer?

The intervention: at ONE step t0, in states where neuron n's pre-activation is negative, let neuron n take that negative
value (h_t0[n] = pre, i.e. the clipped amount c = -pre is not added); every other neuron and every other step keeps its
ReLU.  Compare with the untouched run.  The score of the input x_p read at step t is U[9 - (t - p)] . h_t.

PREDICTIONS, written before the first run (2026-12-15 15:12), after when_off.txt:
  Q1. Neuron 0 (clipped when the maximum is 2 steps old): without the clip the maximum's own score, relative to the mean
      of the other entries, is higher by about 3 c at that step (U[7, 0] = -2.90), stays at least half as large for the
      next two steps, and is below a quarter by the third step later (guess from Runner's relu_identity_mistakes.txt:
      new-error rate 0.48, 0.51, 0.49 at a_M = 2, 3, 4 and 0.12 at a_M = 5).
  Q2. It is gone at the third step because neuron 11's ReLU (neuron 11 sits at zero when the maximum is 5 steps old)
      cuts it off: answers changed three steps after an un-clipping of neuron 0 are < 15% with neuron 11 untouched and
      > 35% with neuron 11's ReLU replaced by the identity as well (against a run with only neuron 11 changed).
  Q3. Neuron 15: without the clip, the score that changes most (per unit c, four steps later) is that of the maximum or
      runner-up that was 3 to 5 steps old at the clip, and it goes down.

  Q4 (added 15:10 after the first run, in which Q1 and Q2 held; the answers changed went 0.51 at j = 3 and 0.18 at
      j = 4 with neuron 11's ReLU removed): the next cut is neuron 10's ReLU (at zero when the maximum is 6 steps old):
      with neurons 11 and 10 both without ReLU, answers changed at j = 4 are > 35%.
  The table by age at the clip step was also added after the first run; no prediction for it.

Output: ../clip_effect.txt.   Run: python -B clip_effect.py   (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, sample, w                          # noqa: E402
import modes as md                                                # noqa: E402

N = 400_000
X = sample(N, seed=1233)
R = np.arange(N)


def forward(h, t_from, unclip=None, lin=()):
    """Steps t_from..9 from state h (N, 16).  unclip = (t0, n): no ReLU for neuron n at step t0.  lin: neurons with no
    ReLU at every step.  Returns states (N, 10 - t_from, 16) and pre-activations."""
    Hs, Zs = [], []
    for t in range(t_from, 10):
        z = X[:, t, None] * w + h @ W.T
        h = np.maximum(z, 0)
        for n in lin:
            h[:, n] = z[:, n]
        if unclip is not None and unclip[0] == t:
            h[:, unclip[1]] = z[:, unclip[1]]
        Hs.append(h); Zs.append(z)
    return np.stack(Hs, 1), np.stack(Zs, 1)


H0, Z0 = forward(np.zeros((N, 16)), 0)
H11, _ = forward(np.zeros((N, 16)), 0, lin=(11,))
H1110, _ = forward(np.zeros((N, 16)), 0, lin=(11, 10))
ans1110 = (H1110[:, 9] @ U.T).argmax(1)
A = W[np.ix_(ORD, ORD)]; Uo = U[:, ORD]
order9 = np.argsort(X, 1); pM9, pS9, pT9 = order9[:, -1], order9[:, -2], order9[:, -3]
ans0 = (H0[:, 9] @ U.T).argmax(1)
ans11 = (H11[:, 9] @ U.T).argmax(1)
out = [f"N(0,1), {N} sequences, seed 1233.  c = the clipped amount, minus the pre-activation.  Untouched accuracy {np.mean(ans0 == pS9):.4f}", ""]

# what a unit of clipped amount is, mode by mode: e_n = sum_k (l_k[n]) r_k  -> length of each mode's part
for n in (0, 15):
    i = ORD.index(n)
    parts = {k: (2 if md.IS_COMPLEX[k] else 1) * np.real(md.RIGHT[k] * md.LEFT[k][i]) for k in md.NAMES}
    assert np.allclose(sum(parts.values()), np.eye(13)[i], atol=1e-8)
    out.append(f"neuron {n}: length of each mode's part of one unit added to the neuron (does not depend on how the modes are scaled): "
               + ", ".join(f"{k} {np.linalg.norm(v):.2f}" for k, v in parts.items()))
out.append("")

for n in (0, 15):
    out.append(f"===== neuron {n}: un-clipped at one step t0 (states where it is clipped at t0, c > 0.3)")
    by_age = np.zeros((5, 8)); by_age_n = np.zeros((5, 8))
    rows_e = {j: [] for j in range(6)}       # per j: (delta/c on max, runner-up, third, mean others older, mean later inputs)
    changed = {j: [] for j in range(8)}
    for t0 in range(2, 10):
        c = -Z0[:, t0, n]
        sel = c > 0.3
        o = np.argsort(X[:, :t0 + 1], 1); pM, pS, pT = o[:, -1], o[:, -2], o[:, -3]
        Mv, Sv = X[R, pM], X[R, pS]
        if n == 0:
            sel &= (t0 - pM == 2)                                   # the case that matters: maximum 2 steps old
        sel &= Sv > 0
        h_prev = H0[:, t0 - 1]
        H1, _ = forward(h_prev, t0, unclip=(t0, n))
        dH = H1 - H0[:, t0:]                                        # (N, 10 - t0, 16)
        # answers at t = 9
        a1 = (H1[:, -1] @ U.T).argmax(1)
        j9 = 9 - t0
        ch = sel & (a1 != ans0)
        names = [np.mean(a1[ch] == p[ch]) if ch.sum() else np.nan for p in (pM9, pS9, pT9)]
        H1b, _ = forward(H11[:, t0 - 1], t0, unclip=(t0, n), lin=(11,))
        a1b = (H1b[:, -1] @ U.T).argmax(1)
        H1c, _ = forward(H1110[:, t0 - 1], t0, unclip=(t0, n), lin=(11, 10))
        a1c = (H1c[:, -1] @ U.T).argmax(1)
        changed[j9] = (sel.sum(), ch.sum() / max(sel.sum(), 1), names, np.mean(c[sel]), np.mean((a1b != ans11)[sel]),
                       np.mean((ans0 == pS9)[sel]), np.mean((a1 == pS9)[sel]), np.mean((a1c != ans1110)[sel]))
        for j in range(0, min(5, 10 - t0)):                         # by age d of the input at t0, all clipped states
            dS = dH[:, j] @ U.T
            for d in range(0, min(8, t0 + 1)):
                by_age[j, d] += (dS[:, 9 - d - j] / c)[sel].sum(); by_age_n[j, d] += sel.sum()
        # scores of fixed inputs, later steps; only sequences whose top two do not change after t0
        later_max = X[:, t0 + 1:].max(1) if t0 < 9 else np.full(N, -np.inf)
        keep = sel & (later_max < Sv)
        for j in range(0, min(6, 10 - t0)):
            t = t0 + j
            dS = dH[:, j] @ U.T                                     # change of all ten outputs at step t
            ent = lambda p: dS[R, 9 - t + p]                        # entry of the input at position p
            others = np.zeros(N); cnt = np.zeros(N)
            for p in range(t0 + 1):
                m_ = (p != pM) & (p != pS) & (p != pT)
                others += np.where(m_, dS[:, 9 - t + p], 0); cnt += m_
            later = np.mean([dS[:, 9 - t + p] for p in range(t0 + 1, t + 1)], 0) if j else np.full(N, np.nan)
            ok = keep & (cnt > 0)
            rows_e[j].append((ok.sum(), (ent(pM) / c)[ok].sum(), (ent(pS) / c)[ok].sum(), (ent(pT) / c)[ok].sum(),
                              (others / np.maximum(cnt, 1) / c)[ok].sum(), np.nansum((later / c)[ok]),
                              (ent(pM) - ent(pS))[ok].sum()))
    out.append("change of each input's score per unit c, j steps after t0 (no later input above the runner-up; mean over states)")
    out.append("   j   states   maximum  runner-up   third   other earlier inputs   inputs after t0 | max minus runner-up, in score units (not per c)")
    for j in range(6):
        a = np.array(rows_e[j]); cnt = a[:, 0].sum()
        if cnt == 0:
            continue
        m = a[:, 1:].sum(0) / cnt
        out.append(f"   {j}  {int(cnt):7d}   {m[0]:+6.2f}    {m[1]:+6.2f}   {m[2]:+6.2f}        {m[3]:+6.2f}              {m[4]:+6.2f}       | {m[5]:+7.2f}")
    out.append("change of the score of the input that was d steps old at t0, per unit c, j steps after t0 (all clipped states; later inputs free)")
    out.append("   measured                                                    | from the weights, every non-pulse neuron on: -U[9-d-j] A^j e_n")
    out.append("   j \ d " + " ".join(f"{d:6d}" for d in range(8)) + "   | " + " ".join(f"{d:6d}" for d in range(8)))
    e = np.eye(13)[ORD.index(n)]
    for j in range(5):
        lin_ = [-(Uo[9 - d - j] @ np.linalg.matrix_power(A, j) @ e) if 9 - d - j >= 0 else np.nan for d in range(8)]
        out.append(f"   {j}     " + " ".join(f"{v:+6.2f}" for v in by_age[j] / np.maximum(by_age_n[j], 1)) + "   | " + " ".join(f"{v:+6.2f}" for v in lin_))
    out.append("answers at step 9, by j = 9 - t0 (all later inputs allowed):")
    out.append("   j   states  mean c  accuracy untouched -> un-clipped   answers changed   changed answer names: final maximum / runner-up / third   | answers changed when neuron 11 has no ReLU either (against neuron 11 alone)")
    for j in range(8):
        if changed[j]:
            cnt, sh, nm, mc, shb, acc0, acc1, shc = changed[j]
            out.append(f"   {j}  {cnt:7d}  {mc:5.2f}        {acc0:.3f} -> {acc1:.3f}                {sh:.3f}          {nm[0]:.2f} / {nm[1]:.2f} / {nm[2]:.2f}                                  | {shb:.3f}   with neurons 11 and 10: {shc:.3f}")
    out.append("")
(HERE.parent / "clip_effect.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
