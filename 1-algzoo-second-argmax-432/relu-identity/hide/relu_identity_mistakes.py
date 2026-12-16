"""Linda, 2026-12-14, step 2: what mistakes does the network make when one neuron's ReLU is replaced by the identity?
Only for the neurons whose accuracy stays at or above 50% (0, 2, 3, 5, 10-15).  N(0,1) inputs, 2^20 sequences, t = 9.

New errors = states the untouched network gets right and the changed one gets wrong (fixed = the reverse).  For the
new errors:
  - what the wrong answer names: the maximum, the third largest, another input (older or younger than the runner-up);
  - where: the new-error rate by the runner-up's age a_S and by the maximum's age a_M;
  - which states: S_9 <= 0, a near tie (S - T) / M < 0.05, quiet (a_M, a_S >= 2, S_9 > 0);
  - when the neuron's input was negative (the only steps where the change acts): at which ages, and how far below 0.
Output: ../relu_identity_mistakes.txt.   Run: python -B relu_identity_mistakes.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w                                         # noqa: E402

NEURONS = [0, 5, 15, 3, 10, 14, 11, 12, 13, 2]


def run(X, lin=None):
    h = np.zeros((len(X), 16)); P = np.zeros((len(X), 10))
    for t in range(10):
        pre = X[:, t, None] * w + h @ W.T
        if lin is not None:
            P[:, t] = pre[:, lin]
        h = np.maximum(pre, 0)
        if lin is not None:
            h[:, lin] = pre[:, lin]
    return h, P


rng = np.random.default_rng(1229)
N = 1 << 20
X = rng.standard_normal((N, 10))
order = np.argsort(X, 1)
pM, pS, pT = order[:, -1], order[:, -2], order[:, -3]               # positions 0..9; age = 9 - position
r = np.arange(N)
M, S, T = X[r, pM], X[r, pS], X[r, pT]
aM, aS = 9 - pM, 9 - pS
h0, _ = run(X)
a0 = (h0 @ U.T).argmax(1)
right0 = a0 == pS
quiet = (aM >= 2) & (aS >= 2) & (S > 0)
tie = (S - T) / np.abs(M) < 0.05
out = [f"N(0,1), 2^20 sequences (seed 1229); untouched accuracy {right0.mean():.4f}", ""]
for n in NEURONS:
    h1, P = run(X, n)
    a1 = (h1 @ U.T).argmax(1)
    right1 = a1 == pS
    new = right0 & ~right1; fixed = ~right0 & right1
    out.append(f"== neuron {n}: accuracy {right1.mean():.4f}; new errors {new.mean():.2%} of states, fixed {fixed.mean():.2%}")
    if new.sum() < 200:
        negs = (P < 0).any(1)
        out.append(f"   too few new errors to catalogue. Its input is negative at some step in {negs.mean():.1%} of sequences;"
                   f" of those, all inputs so far negative at that step in "
                   f"{np.mean(np.all([(np.maximum.accumulate(X, 1)[:, t] <= 0) | (P[:, t] >= 0) for t in range(10)], 0)[negs]):.1%}")
        out.append("")
        continue
    k = new
    nm = {"the maximum": a1 == pM, "the third largest": a1 == pT,
          "another input older than the runner-up": (~np.isin(a1, [])) & (a1 != pM) & (a1 != pT) & (a1 != pS) & (a1 < pS),
          "another input younger than the runner-up": (a1 != pM) & (a1 != pT) & (a1 != pS) & (a1 > pS)}
    out.append("   wrong answer names: " + "; ".join(f"{lab} {v[k].mean():.0%}" for lab, v in nm.items())
               + f"; of these, the newest input x_9 {(a1 == 9)[k].mean():.0%}")
    out.append("   new-error rate by a_S = 0..9: " + " ".join(f"{new[aS == a].mean():.3f}" for a in range(10)))
    out.append("   new-error rate by a_M = 0..9: " + " ".join(f"{new[aM == a].mean():.3f}" for a in range(10)))
    out.append(f"   new errors with S_9 <= 0: {(S <= 0)[k].mean():.0%} (of all states {(S <= 0).mean():.0%}); near tie: "
               f"{tie[k].mean():.0%} ({tie.mean():.0%}); quiet: {quiet[k].mean():.0%} ({quiet.mean():.0%})")
    neg = P < 0
    out.append("   its input negative, by age 9..0 (step 0..9): in new errors " + " ".join(f"{neg[k, t].mean():.2f}" for t in range(10))
               + " | all states " + " ".join(f"{neg[:, t].mean():.2f}" for t in range(10)))
    depth = np.where(neg, -P, 0).max(1)
    out.append(f"   deepest negative input, median: new errors {np.median(depth[k]):.2f}, all states with a negative input "
               f"{np.median(depth[neg.any(1)]):.2f}")
    out.append("   its input negative at the last step, by a_M = 0..9: " + " ".join(f"{neg[aM == a, 9].mean():.2f}" for a in range(10)))
    late = neg[:, 9]; early = neg[:, :9].any(1) & ~late
    out.append(f"   new-error rate: input negative at the last step {new[late].mean():.3f}; negative only earlier {new[early].mean():.3f};"
               f" never negative {new[~neg.any(1)].mean():.3f}")
    out.append("")
txt = "\n".join(out)
print(txt)
(HERE.parent / "relu_identity_mistakes.txt").write_text(txt + "\n", encoding="utf-8")
