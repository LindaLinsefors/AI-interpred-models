"""Runner, 2026-12-30 (units brainstorm). What is in the slots of real states?

Slot contents m[a], a = 2..9 (runner_slots3.py), at the last step of natural sequences (N(0,1)), S_9 > 0.
Roles of the input of age a: maximum; runner-up that was never the maximum ("came second"); runner-up that was the
maximum before ("was overtaken"); earlier contender (was maximum or runner-up when it arrived or later, is neither now);
never a contender.
Prints mean and sd of m[a] / M per role and age, and how the answer reads: the scores rebuilt from the parts
   slots | level | clock | trans | echo | neurons 4, 5, 9 read directly
as mean of (score of the runner-up - score of X) for X = maximum, third largest, newest input.
Output: runner_slots4.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_slots3 import B, IS_COMPLEX, LEFT, RIGHT, SLOT, U, W, o, w   # noqa: E402
from common import sample                                                # noqa: E402

N = 400_000
X = sample(N, seed=1231); R = np.arange(N)
h = np.zeros((N, 16))
M = np.full(N, -np.inf); S = np.full(N, -np.inf); pM = np.full(N, -1); pS = np.full(N, -1)
ever_max = np.zeros((N, 10), bool); contender = np.zeros((N, 10), bool)
for t in range(10):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    x = X[:, t]
    newM = x > M; newS = ~newM & (x > S)
    S = np.where(newM, M, np.where(newS, x, S)); pS = np.where(newM, pM, np.where(newS, t, pS))
    M = np.where(newM, x, M); pM = np.where(newM, t, pM)
    ever_max[:, t] = newM & (x > 0); contender[:, t] = (newM | newS) & (x > 0)
m = h[:, o] @ SLOT.T                                                     # (N, 8): ages 2..9
ok = S > 0
out = [f"{N:,} sequences, final states with S > 0: {ok.sum():,}", "",
       "slot content / M: mean (sd) by role of the input of age a, and number of states"]
ages = np.arange(2, 10)
roles = {"maximum": lambda p: pM == p, "runner-up, came second": lambda p: (pS == p) & ~ever_max[:, p],
         "runner-up, was overtaken": lambda p: (pS == p) & ever_max[:, p],
         "earlier contender": lambda p: contender[:, p] & (pM != p) & (pS != p),
         "never a contender": lambda p: ~contender[:, p]}
out.append(f"{'role':26s}" + "".join(f"     a={a}      " for a in ages))
for r, f in roles.items():
    line = f"{r:26s}"
    for i, a in enumerate(ages):
        k = ok & f(9 - a)
        v = m[k, i] / M[k]
        line += f" {v.mean():+5.1f} ({v.std():4.1f}) "
    out.append(line)
# score margins by part
Us = U[::-1]                                                             # row a = age a
parts = {"slots": (m @ B.T) @ Us[:, o].T}
for k in ("level", "clock", "trans", "echo"):
    z = h[:, o] @ LEFT[k]
    parts[k] = ((2 if IS_COMPLEX[k] else 1) * np.real(z[:, None] * RIGHT[k][None])) @ Us[:, o].T
for p in (4, 5, 9):
    parts[f"n{p}"] = h[:, [p]] @ Us[:, [p]].T
tot = h @ Us.T
assert np.allclose(sum(parts.values()), tot, atol=1e-6)
order = np.argsort(X, 1); pT = order[:, -3]
quiet = ok & (9 - pM >= 2) & (9 - pS >= 2)
out += ["", f"quiet final states (maximum and runner-up at least 2 old, S > 0): {quiet.sum():,}; accuracy "
        f"{np.mean(tot[quiet].argmax(1) == (9 - pS)[quiet]):.3f}",
        "score of the runner-up minus score of X, in units of M, by part: mean (sd)",
        f"{'X':20s}" + "".join(f"{k:>16s}" for k in parts) + f"{'all':>16s}"]
for lab, p in (("maximum", pM), ("third largest", pT), ("newest input", np.full(N, 9)), ("previous input", np.full(N, 8))):
    k = quiet & (p != pS)
    line = f"{lab:20s}"
    for v in list(parts.values()) + [tot]:
        d = (v[R, 9 - pS] - v[R, 9 - p])[k] / M[k]
        line += f"{d.mean():+9.1f} ({d.std():4.1f})"
    out.append(line)
ans = {"slots only": parts["slots"], "slots + trans + echo": parts["slots"] + parts["trans"] + parts["echo"],
       "slots + level + clock": parts["slots"] + parts["level"] + parts["clock"],
       "slots, ages 2..9 only": np.where(np.arange(10) >= 2, parts["slots"], -np.inf),
       "slots + clock, ages 2..9": np.where(np.arange(10) >= 2, parts["slots"] + parts["clock"], -np.inf),
       "largest slot content": np.concatenate([np.full((N, 2), -np.inf), m], 1)}
out += ["", "quiet states: how often is the runner-up on top if the answer is read from"]
for lab, v in ans.items():
    a = v[quiet].argmax(1)
    out.append(f"   {lab:28s} {np.mean(a == (9 - pS)[quiet]):.3f}   (same answer as the network {np.mean(a == tot[quiet].argmax(1)):.3f})")
txt = "\n".join(out)
print(txt)
(HERE / "runner_slots4.txt").write_text(txt + "\n", encoding="utf-8")
