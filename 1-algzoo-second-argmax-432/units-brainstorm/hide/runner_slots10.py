"""Runner, 2026-12-30 (units brainstorm). Two memories?  A swap test.

Hypothesis: between events the 13 non-pulse neurons hold two separate memories,
   bar memory   = level + clock (3 numbers): the maximum, its lead and its age; read by the thresholds
   mark memory  = the eight slots + transient + echo (10 numbers): a mark per past input; read by the scores
Test: quiet states A and B at the same step t (maximum and runner-up at least 2 old, S > 0), B rescaled to A's maximum.
State C = bar memory of B + mark memory of A.  Then continue with
   (0) nothing: read the answer                    prediction: A's runner-up
   (1) a new maximum x = 1.5 M, then read          prediction: B's MAXIMUM position (the hand decides which cell is stamped)
   (2) the same, then two small inputs             prediction: the same
and the mirror state D = bar memory of A + mark memory of B: (0) B's runner-up, (1) A's maximum.
Guess before running: (0) > 90%, (1) 70-90%.
Only pairs in which the positions of A's and B's maxima and runners-up are all different.
Output: runner_slots10.txt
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
N = 400_000
X = sample(N, seed=1236); R = np.arange(N)
out = ["share of answers (argmax over the entries that exist) that name ...", ""]
hdr = f"{'':52s}" + "".join(f"{c:>12s}" for c in ("A's max", "A's 2nd", "B's max", "B's 2nd", "new input", "other"))


def run(h, xs):
    for x in xs:
        h = np.maximum(x[:, None] * w + h @ W.T, 0)
    return h


for t in (5, 6, 7):
    h = np.zeros((N, 16)); M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1)
    for s in range(t + 1):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0); x = X[:, s]
        newM = x > M; newS = ~newM & (x > S)
        S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, s, pS))
        M = np.where(newM, x, M); pM = np.where(newM, s, pM)
    q = np.flatnonzero((S > 0) & (t - pM >= 2) & (t - pS >= 2) & (h[:, 4] == 0) & (h[:, 9] == 0))
    rng = np.random.default_rng(t); a, b = rng.permutation(q), rng.permutation(q)
    d = (pM[a] != pM[b]) & (pS[a] != pS[b]) & (pM[a] != pS[b]) & (pS[a] != pM[b]); a, b = a[d], b[d]
    hA = h[a] / M[a][:, None]; hB = h[b] / M[b][:, None]
    out += [f"t = {t}: {len(a):,} pairs", hdr]
    for lab, bar, mark in (("C: bar memory of B, marks of A", hB, hA), ("D: bar memory of A, marks of B", hA, hB),
                           ("(control) all of A", hA, hA)):
        c = mark.copy()
        c[:, o] = mark[:, o] + (bar[:, o] - mark[:, o]) @ BAR.T
        neg = np.minimum(c, 0)
        n = len(a); small = lambda: rng.uniform(-0.5, 0.1, n)
        for lab2, xs in (("read at once", []), ("then a new maximum 1.5 M", [np.full(n, 1.5)]),
                         ("then 1.5 M and two small inputs", [np.full(n, 1.5), small(), small()][: 1 + 9 - t])):
            hh = run(c, xs); T = t + len(xs)
            sc = (hh @ U.T)[:, 9 - T:]                                     # entries of x_0..x_T
            ans = sc.argmax(1)
            f = [np.mean(ans == pM[a]), np.mean(ans == pS[a]), np.mean(ans == pM[b]), np.mean(ans == pS[b]), np.mean(ans == t + 1) if xs else 0.0]
            out.append(f"  {lab:32s} {lab2:34s}"[:66].ljust(66) + "".join(f"{v:9.3f}   " for v in f + [1 - sum(f)]))
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots10.txt").write_text(txt + "\n", encoding="utf-8")
