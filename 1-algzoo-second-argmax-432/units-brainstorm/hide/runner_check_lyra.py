"""Runner, 2026-12-30 (units brainstorm, round 3). Lyra's rule without fitted numbers, rebuilt from its description in
units_joint.md section 6 (I have not opened lyra_pair_rule.py's rule for this).

Zero-one history: the real network up to and including the second 1.  After that, each step:
    h' = W h, but neurons 4, 9 = 0; neurons 0, 3, 15 clipped at 0; neuron 5 = [W5 h]+;
    neuron 9 = [W9 h]+ on the first step after the second 1 only;  if the new entry is a 1, add E = w with 4, 5, 9 zeroed.
(1) 45 pairs: rms error of the ten centred scores, and of the older-minus-newer margin, against the real network.
(2) natural sequences, both top inputs 2+ steps old, S > 0: real state with its slice sum replaced by the rule's (accuracy, agreement);
    the slice sum alone, real zero-one states and the rule's.
(3) tie-break: for the top two inputs u then v, d steps apart: start from [u W p_(d-1) + v w]+ when v arrives, then the rule
    (option: neurons 10, 11 clipped too).  Add (this - the two slices of the pair by themselves) to the slice sum of the whole history.
Output: runner_check_lyra.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

E = w.copy(); E[[4, 5, 9]] = 0


def follow(h, first, mark, clip=(0, 3, 15)):
    """one step of the rule; h (n, 16); first (n,) = this is the first step after the second mark; mark (n,) = new entry is a 1"""
    pre = h @ W.T; new = pre.copy(); new[:, [4, 9]] = 0
    for n in (*clip, 5):
        new[:, n] = np.maximum(pre[:, n], 0)
    new[:, 9] = np.where(first, np.maximum(pre[:, 9], 0), 0)
    return new + mark[:, None] * E


bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)      # bits[m, t] = entry t of history m
real, rule = np.zeros((1024, 16)), np.zeros((1024, 16)); count = np.zeros(1024)
for t in range(10):
    b = bits[:, t]; full = np.maximum(rule @ W.T + b[:, None] * w, 0)
    was2 = count >= 2; first = was2 & (since == 1) if t else np.zeros(1024, bool)
    rule = np.where(was2[:, None], follow(rule, first, b), full)
    count += b; since = np.where((count == 2) & (b > 0), 1, (since + 1) if t else 0)
    real = np.maximum(real @ W.T + b[:, None] * w, 0)
pairs = np.where(bits.sum(1) == 2)[0]; i, j = np.array([np.where(bits[m])[0] for m in pairs]).T
c = lambda s: s - s.mean(1, keepdims=True)
sr, sl = real[pairs] @ U.T, rule[pairs] @ U.T; R = np.arange(45); mg = lambda s: s[R, i] - s[R, j]
rms = lambda v: np.sqrt(np.mean(np.square(v)))
out = [f"(1) 45 pairs: centred scores rms error {rms(c(sr) - c(sl)):.2f}; older minus newer {rms(mg(sr) - mg(sl)):.2f}  (Lyra: 0.56 and 0.55)",
       f"    all 1023 zero-one histories: centred scores rms error {rms(c(real @ U.T)[1:] - c(rule @ U.T)[1:]):.2f}", ""]


def slices(X, H):
    """sum over heights: H[mask of the inputs above y] x width, positive heights only"""
    od = np.argsort(-X, 1); V = np.maximum(np.take_along_axis(X, od, 1), 0); g = V - np.c_[V[:, 1:], np.zeros(len(X))]
    m = np.cumsum(1 << od, 1)
    return sum(g[:, [k]] * H[m[:, k]] for k in range(X.shape[1]))


def pair_run(X, clip):
    """the top two inputs alone, joined at the arrival of the later one, then the rule"""
    n = len(X); od = np.argsort(-X, 1); a, b = np.sort(od[:, :2], 1).T; r = np.arange(n); u, v = X[r, a], X[r, b]
    p = [np.maximum(w, 0)]
    for _ in range(9):
        p.append(np.maximum(W @ p[-1], 0))
    h = np.maximum(u[:, None] * (np.stack(p)[b - a - 1] @ W.T) + v[:, None] * w, 0)
    for k in range(1, 10):
        go = 9 - b >= k
        if go.any():
            h[go] = follow(h[go], np.full(go.sum(), k == 1), np.zeros(go.sum()), clip)
    return h


out.append("(2), (3) natural sequences, both top inputs at least two steps old, S > 0: accuracy | agreement with the network")
for seed in (1370, 1371):
    X = sample(150_000, seed=seed); od = np.argsort(-X, 1); r = np.arange(len(X)); k = (X[r, od[:, 1]] > 0) & (od[:, :2].max(1) <= 7)
    X = X[k]; y = np.argsort(X, 1)[:, -2]; h = np.zeros((len(X), 16))
    for t in range(10):
        h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
    net = (h @ U.T).argmax(1); f = lambda s: f"{np.mean((s @ U.T).argmax(1) == y):.3f} | {np.mean((s @ U.T).argmax(1) == net):.3f}"
    Sr, Sl = slices(X, real), slices(X, rule); top2 = np.zeros_like(X); r = np.arange(len(X)); od = np.argsort(-X, 1)
    for q in (0, 1):
        top2[r, od[:, q]] = X[r, od[:, q]]
    out += [f"  seed {seed}, n = {len(X):,}", f"    the network                                                    {f(h)}",
            f"    slice sum replaced by the rule's, everything else real          {f(h - Sr + Sl)}      (Lyra 0.951 | 0.977)",
            f"    slice sum alone, real zero-one states                           {f(Sr)}      (Lyra 0.551-0.557)",
            f"    slice sum alone, the rule's                                     {f(Sl)}      (Lyra 0.546)"]
    pr, pl = slices(top2, real), slices(top2, rule)
    for lab, clip in (("0, 3, 15", (0, 3, 15)), ("0, 3, 10, 11, 15", (0, 3, 10, 11, 15))):
        J = pair_run(top2, clip)
        out.append(f"    + tie-break, neurons {lab:17s} clipped: real slices {f(Sr + J - pr)};  the rule throughout {f(Sl + J - pl)}")
out.append("    (Lyra: real slices 0.924, with 10 and 11 clipped 0.959; the rule throughout 0.916)")
txt = "\n".join(out); print(txt); (HERE / "runner_check_lyra.txt").write_text(txt + "\n", encoding="utf-8")
