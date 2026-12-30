"""Runner, 2026-12-30 (units brainstorm, round 3). One formula for the scores?

In a 0-1 slice: a lone 1 scores about as low as a new 0 (0.15 below), two or more 1s score 1 above it (in units of 61.8 points).
As one formula:  score / 61.8 = [this input reaches y] + c [another input reaches y],  c = 1.15.
Summed over heights this is exactly      score_i / 61.8 = x_i+ + c L_i,   L_i = largest of the OTHER inputs (positive part).
L_i is M for every input except the maximum, where it is S.  So relative to a new 0 (whose L is M):
      r(runner-up) = S,     r(maximum) = M + c S - c M = S - (c - 1)(M - S),    r(third) = T.
(1) c from the zero-one runs: lone 1 against a new 0, by age (1..9), and two or more.
(2) natural states, 4..8 inputs read, S > 0.2 M: least squares  r(maximum) = a M + b S  and  r(runner-up) = a M + b S, all ages and by
    age of the maximum; share of variance left; the formula with c from (1) as is, and with one more number (- d M, the conflicts).
(3) does the formula, read as a rule, name what the network names?  Scores of the top two + new input from the formula against the
    network's margin runner-up - maximum: correlation, slope.
Guess before running: r(runner-up): a = 0 +- 0.03, b = 1 +- 0.03.  r(maximum): b about 1.15, a about -0.15 - 0.07 = -0.22.
Output: runner_one_formula.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us, K = U[::-1], 61.8


def read(h):
    """(score of each age - score of the newest place) / K after one more input of 0; column a = age at that reading"""
    z = np.maximum(h @ W.T, 0) @ Us.T
    return (z - z[:, [0]]) / K


out = ["(1) lone 1, remembered value by its age at the reading: "]
h = np.maximum(w, 0)[None]; lone = []
for a in range(1, 9):
    lone.append(read(h)[0, a]); h = np.maximum(h @ W.T, 0)
c = 1 - np.mean(lone); out[0] += " ".join(f"{v:+.2f}" for v in lone) + f"   mean {np.mean(lone):+.2f}, so c = {c:.2f}"
bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float); two = []
for t in range(2, 9):
    m = bits[:2 ** t, :t]; m = m[m.sum(1) >= 2]; h = np.zeros((len(m), 16))
    for s in range(t):
        h = np.maximum(m[:, s, None] * w + h @ W.T, 0)
    r = read(h)[:, 1:t + 1][:, ::-1]; two.append(r[m > 0])
two = np.concatenate(two); out.append(f"    two or more 1s, remembered value of each 1: mean {two.mean():+.2f}, sd {two.std():.2f}")

rM, rS, M_, S_, aM = [], [], [], [], []
for t in (4, 5, 6, 7, 8):
    X = sample(120_000, seed=1400 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = np.maximum(X[:, s, None] * w + h @ W.T, 0)
    od = np.argsort(-X, 1); R = np.arange(len(X)); M, S = X[R, od[:, 0]], X[R, od[:, 1]]; k = S > 0.2 * M; r = read(h)
    rM.append(r[R, t - od[:, 0]][k]); rS.append(r[R, t - od[:, 1]][k]); M_.append(M[k]); S_.append(S[k]); aM.append((t - od[:, 0])[k])
rM, rS, M, S, aM = map(np.concatenate, (rM, rS, M_, S_, aM))
G = np.c_[M, S]
left = lambda y, f: np.var(y - f) / np.var(y)
sd = lambda e: f"{np.sqrt(np.mean((e / M) ** 2)):.3f}"
out += ["", f"(2) natural states, n = {len(M):,}; fits r = a M + b S; variance left; rms error in units of M"]
for lab, y in (("runner-up", rS), ("maximum", rM)):
    co = np.linalg.lstsq(G / M[:, None], y / M, rcond=None)[0]; f = G @ co
    out.append(f"    {lab:10s} all ages: a = {co[0]:+.3f}, b = {co[1]:+.3f};  variance left {left(y, f):.4f}, rms error {sd(y - f)}")
f1 = S - (c - 1) * (M - S); d = np.median((f1 - rM) / M)
out.append(f"    maximum, formula S - (c - 1)(M - S) with c = {c:.2f} from (1): rms error {sd(rM - f1)}, median error {np.median((f1 - rM) / M):+.3f};  minus d M, d = {d:.3f}: rms error {sd(rM - f1 + d * M)}")
out.append(f"    for comparison, maximum held at S - 0.11 M: rms error {sd(rM - S + 0.11 * M)};  runner-up at S: rms error {sd(rS - S)}")
out.append("    maximum by its age:   " + "   ".join(f"{a}: a {q[0]:+.2f} b {q[1]:+.2f}" for a in range(1, 9)
                                                      for q in [np.linalg.lstsq((G / M[:, None])[aM == a], (rM / M)[aM == a], rcond=None)[0]]))
txt = "\n".join(out); print(txt); (HERE / "runner_one_formula.txt").write_text(txt + "\n", encoding="utf-8")
