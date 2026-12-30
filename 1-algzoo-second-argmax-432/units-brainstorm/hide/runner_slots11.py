"""Runner, 2026-12-30 (units brainstorm). Swap test, second look: does the hand's LENGTH matter as the rule says?

runner_slots10.py: with B's bar memory (level + clock) and A's marks, a new maximum made the network name B's maximum in only
42-45% (my guess was 70-90%).  The rule "stamp = lead of the maximum, added to whatever mark the cell already has" predicts
when it should: the stamp on B's maximum's cell is worth M - S_B, that cell already carries A's mark for that input (worth
about max(x_A[j], floor)), and the rivals are A's runner-up and A's maximum, both worth S_A.  So B's maximum should win when
     gain = (M - S_B) - (S_A - max(x_A[j], f S_A)) > 0,       f = 0.75 (neuron 5's bar; not fitted)
Prints the share naming B's maximum by bins of gain, and by S_A and S_B.  Predicted: a step at gain = 0.
Output: runner_slots11.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import IS_COMPLEX, LEFT, NAMES, RIGHT, U, W, o, w      # noqa: E402
from common import sample                                                # noqa: E402

P = {k: (2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k])) for k in NAMES}
BAR = P["level"] + P["clock"]
N = 600_000
X = sample(N, seed=1237); R = np.arange(N)
rows = []
for t in (5, 6, 7):
    h = np.zeros((N, 16)); M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1)
    for s in range(t + 1):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0); x = X[:, s]
        newM = x > M; newS = ~newM & (x > S)
        S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, s, pS))
        M = np.where(newM, x, M); pM = np.where(newM, s, pM)
    q = np.flatnonzero((S > 0) & (t - pM >= 2) & (t - pS >= 2) & (h[:, 4] == 0) & (h[:, 9] == 0))
    rng = np.random.default_rng(t); a, b = rng.permutation(q), rng.permutation(q)
    d = (pM[a] != pM[b]) & (pS[a] != pM[b]); a, b = a[d], b[d]
    hA, hB = h[a] / M[a][:, None], h[b] / M[b][:, None]
    c = hA.copy(); c[:, o] += (hB[:, o] - hA[:, o]) @ BAR.T
    hh = np.maximum(1.5 * w + c @ W.T, 0)
    ans = (hh @ U.T)[:, 8 - t:].argmax(1)
    SA, SB, xj = S[a] / M[a], S[b] / M[b], X[a, pM[b]] / M[a]
    rows.append(np.stack([SA, SB, xj, ans == pM[b], ans == pM[a], ans == pS[a], t + 1 - pM[b]], 1))
D = np.concatenate(rows); SA, SB, xj, isB, isAm, isA2, e = D.T
gain = (1 - SB) - (SA - np.maximum(xj, 0.75 * SA))
out = [f"{len(D):,} pairs, t = 5, 6, 7", "", "share naming B's maximum | A's maximum | A's runner-up, by gain"]
edges = np.array([-0.5, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (gain >= lo) & (gain < hi)
    if k.sum() > 100:
        out.append(f"   {lo:+.2f} .. {hi:+.2f}   n {k.sum():7,}   {isB[k].mean():.3f} | {isAm[k].mean():.3f} | {isA2[k].mean():.3f}")
out += ["", "share naming B's maximum by S_A / M (rows) and S_B / M (columns)", "            " + "".join(f"  {l:.1f}-{l + .2:.1f}" for l in np.arange(0, 1, .2))]
for l in np.arange(0, 1, .2):
    line = f"  {l:.1f}-{l + .2:.1f}   "
    for m in np.arange(0, 1, .2):
        k = (SA >= l) & (SA < l + .2) & (SB >= m) & (SB < m + .2)
        line += f"  {isB[k].mean():7.3f}" if k.sum() > 50 else "        -"
    out.append(line)
out += ["", "same, gain > 0.2, by the age e of B's maximum at the new maximum"]
for ee in range(3, 9):
    k = (gain > 0.2) & (e == ee)
    if k.sum() > 50:
        out.append(f"   e = {ee}: {isB[k].mean():.3f}   (n {k.sum():,})")
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots11.txt").write_text(txt + "\n", encoding="utf-8")
