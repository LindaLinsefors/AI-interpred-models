"""Runner, 2026-12-30 (units brainstorm, round 3). Do neuron 9 and the ReLUs of neurons 0, 11, 10 share one job: keep a new
maximum hidden while it is young?  Measured in remembered values.

A new maximum arrives (the old one becomes the runner-up S, S > 0.2 M); all later inputs stay below S (their sign and size natural).
Remembered value r of an old input, linear reading: (its score - score of the newest place) / 61.8 after one more input of 0.
Arms, each ONE change at ONE step, everything after that runs normally:
   9 off     neuron 9 set to 0 when the maximum is 1 step old
   5 off     neuron 5 set to 0 when the maximum is 1 step old
   0 open    neuron 0 without its ReLU when the maximum is 2 steps old  (relu-neurons-0-15: that is when it is clipped)
   11 open   neuron 11 without its ReLU when the maximum is 5 steps old
   10 open   neuron 10 without its ReLU when the maximum is 6 steps old
Read at maximum age 1..7: change of r, in units of M, of the maximum, the runner-up, the largest of the others; and how often the
network names the maximum.  Split at the end by e = how old the runner-up was when the maximum arrived.
Written before running: 9 off, 0 open, 11 open and 10 open each raise the maximum's r by 0.1 M or more from their step on, and move the
runner-up and the best other by less than 0.05 M (medians).  5 off LOWERS the maximum's r (its mark is what the others suppress).
Output: runner_keep_hidden.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

Us, K, N = U[::-1], 61.8, 250_000
ARMS = {"9 off": (9, 1, "off"), "5 off": (5, 1, "off"), "0 open": (0, 2, "open"), "11 open": (11, 5, "open"), "10 open": (10, 6, "open")}
rows = {}
for t0 in (3, 4, 5):                                                     # step of the new maximum; ages up to 9 - 1 - t0 can be read
    X = sample(N, seed=1390 + t0)
    M0 = X[:, :t0].max(1); k = (X[:, t0] > M0) & (M0 > 0.2 * X[:, t0]); X = X[k]; M0 = M0[k]
    X[:, t0 + 1:] = np.where(X[:, t0 + 1:] < M0[:, None], X[:, t0 + 1:], -np.abs(X[:, t0 + 1:]))   # later inputs below S
    M, p = X[:, t0], X[:, :t0].argmax(1); n = len(X); R = np.arange(n); e = t0 - p


    def run(arm=None):
        h = np.zeros((n, 16)); out = []
        for t in range(9):
            pre = X[:, t, None] * w + h @ W.T; h = np.maximum(pre, 0); a = t - t0
            if arm and a == ARMS[arm][1]:
                q, _, how = ARMS[arm]; h[:, q] = 0 if how == "off" else pre[:, q]
            if a >= 1:
                z = np.maximum(h @ W.T, 0) @ Us.T; r = (z - z[:, [0]]) / K        # r[:, age + 1]
                o = r[:, 1:t + 2].copy(); iM, iS = a, t - p; o[:, iM] = -9; o[R, iS] = -9
                out.append(np.stack([r[:, a + 1], r[R, t - p + 1], o.max(1), ((h @ Us.T)[:, :t + 1].argmax(1) == a) * M], 1) / M[:, None])
        return np.stack(out)                                             # (ages, n, 4)

    base = run()
    rows.setdefault("base", []).append((base, e, M0 / M))
    for arm in ARMS:
        rows.setdefault(arm, []).append((run(arm), e, M0 / M))


def pool(arm, a, sel=lambda e: e > 0):
    """values at maximum age a, over the t0 for which it exists"""
    return np.concatenate([v[a - 1][sel(e)] for v, e, _ in rows[arm] if len(v) >= a])


q = lambda v: f"{np.median(v):+.2f} [{np.quantile(v, .1):+.2f}, {np.quantile(v, .9):+.2f}]"
s0 = lambda a: np.concatenate([np.broadcast_to(s, (1, len(s)))[0] for v, e, s in rows["base"] if len(v) >= a])
out = ["network as it is: remembered value minus S, units of M, median [10%, 90%]; maximum named", "   age of the maximum |      the maximum      |     the runner-up     |  the largest other    | names the maximum"]
for a in range(1, 6):
    b = pool("base", a); S = s0(a)
    out.append(f"          {a}           | {q(b[:, 0] - S)} | {q(b[:, 1] - S)} | {q(b[:, 2] - S)} | {b[:, 3].mean():.3f}")
for arm, (nn, at, how) in ARMS.items():
    out += ["", f"{arm}, once, when the maximum is {at} step(s) old: change of r", "   read at age        |      the maximum      |     the runner-up     |  the largest other    | names the maximum (was)"]
    for a in range(at, 6):
        b, c = pool("base", a), pool(arm, a)
        out.append(f"          {a}           | {q(c[:, 0] - b[:, 0])} | {q(c[:, 1] - b[:, 1])} | {q(c[:, 2] - b[:, 2])} | {c[:, 3].mean():.3f} ({b[:, 3].mean():.3f})")
    if at <= 3:
        a = at + 1; out.append("     read one step later, by e = age of the runner-up when the maximum arrived; maximum's change | names the maximum: "
                               + "  ".join(f"e={j}: {np.median(pool(arm, a, lambda e: e == j)[:, 0] - pool('base', a, lambda e: e == j)[:, 0]):+.2f}|{pool(arm, a, lambda e: e == j)[:, 3].mean():.2f}" for j in range(1, 6)))
txt = "\n".join(out); print(txt); (HERE / "runner_keep_hidden.txt").write_text(txt + "\n", encoding="utf-8")
