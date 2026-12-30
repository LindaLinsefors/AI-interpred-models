"""Juniper, 2026-12-30 (units brainstorm). Is neuron 5's threshold 'the average score of the old inputs'?

A state h_t has scores s = U h_t (row 9 - a = the input of age a).  Neuron 5's next pre-activation is W[5] . h_t.
Both are linear in h_t, so the question is exact linear algebra on the weights:
  how much of the vector W[5] lies in the span of the ten rows of U, and with which coefficients?
Guess before running: most of W[5] (over 80% of its squared length) is in that span; the coefficient on the newest
input's row (age 0) is positive and those on the old rows (ages 2..9) are negative and of similar size, so that
neuron 5 reads 'score of the newest input minus the average score of the old inputs'.
The same split for the other reading rows of W, for comparison.
Output: juniper_08_reader5.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, w, run, sample   # noqa: E402

out = []
P = out.append

# weight the fit by how much each neuron varies in real states, so that 'share explained' is about real states
X = sample(100_000, seed=1234)
H = run(X)[:, 2:].reshape(-1, 16)
C = H.T @ H / len(H)                                   # second-moment matrix of states (t >= 2)


def split(row, basis):
    """Best combination of `basis` rows for `row`, measured on real states: minimise E[(row.h - b.basis.h)^2]."""
    Gm = basis @ C @ basis.T
    b = np.linalg.lstsq(Gm, basis @ C @ row, rcond=None)[0]
    res = row - b @ basis
    return b, 1 - (res @ C @ res) / (row @ C @ row)


P("share of each neuron's next pre-activation (variance over real states, t >= 2, about zero) that is a combination of "
  "the ten scores")
for n in range(16):
    b, r2 = split(W[n], U)
    P(f"   neuron {n:2d}: {r2:6.3f}")
P("")
b, r2 = split(W[5], U)
P(f"neuron 5: share {r2:.3f}. coefficients on the scores by age of the input (age 0 = newest):")
P("   age    " + " ".join(f"{a:7d}" for a in range(10)))
P("   coef   " + " ".join(f"{b[9 - a]:7.3f}" for a in range(10)))
P(f"   sum of the coefficients: {b.sum():.3f};  mean over ages 2..9: {np.mean([b[9 - a] for a in range(2, 10)]):.3f}")
P("")
# add the level reading (neuron 4's row, i.e. the ceiling) and neuron 5's own previous firing as extra readings
for extra, name in (([W[4]], "+ neuron 4's reading row"), ([W[4], np.eye(16)[5]], "+ neuron 4's row and h_5 itself")):
    Bm = np.vstack([U] + extra)
    b2, r2b = split(W[5], Bm)
    P(f"neuron 5 with {name}: share {r2b:.3f}; score coefficients by age: "
      + " ".join(f"{b2[9 - a]:6.3f}" for a in range(10)) + "; extra: " + " ".join(f"{v:6.3f}" for v in b2[10:]))
P("")
# the simplest form: pre_5 ~ k (s_0 - mean of s_2..s_9) + ...
d = U[9] - U[:8].mean(0)                               # newest minus mean of ages 2..9 (positions 0..7)
for basis, name in ((np.array([d]), "k (s_newest - mean of old scores)"),
                    (np.array([d, W[4]]), "the same + neuron 4's reading row"),
                    (np.array([d, W[4], np.eye(16)[5]]), "the same + neuron 4's row + h_5")):
    bb, rr = split(W[5], basis)
    P(f"   {name}: share {rr:.3f}, coefficients " + " ".join(f"{v:7.4f}" for v in bb))

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_08_reader5.txt").write_text(txt + "\n", encoding="utf-8")
