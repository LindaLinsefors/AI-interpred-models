"""Runner, 2026-12-30 (units brainstorm, round 5). Kestrel's amendment (c): the 'one number per old input' modes have a second reader.
Kestrel: hiding the short clock from neurons 1, 6, 7, 8, 4 (linear rule intact) changes 27% of answers, the three sharper modes 3%, transient 8%.

Threshold of neuron n for the next input = -(W[n] . h) / w[n] = sum over modes k of share[n, k] + the pulse neurons' share.
(1) rms of share[n, k] / M over natural states (S > 0.2 M).
(2) the same shares after a single 1, by its age a: the p_n(a) of units.md, split by mode.
(3) is the short clock's (transient's) share just the hidden lead again?  Variance of share / M left by  (M - S) g(a) / M,  g = the lone-1
    share, nothing fitted; and by  (M - S) g(a) + c S  (one number c per neuron).
(4) hide test. A neuron n that is on by default passes on pre + ReLU(-pre). In the correction ReLU(-pre) only, pre is replaced by pre minus
    the hidden mode's part (neuron 4, off by default: ReLU(pre) with pre changed). Accuracy and share of answers changed.
    'only its lead part' hides (M - S) g(a) instead of the real share; 'all but its lead part' hides the rest.
Guesses before running: Kestrel's numbers reproduce within 3 points; the short clock's share is mostly lead (more than 70% of its variance).
Output: runner_second_reader.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, ORD, RIGHT                   # noqa: E402

o, RD = np.array(ORD), [4, 1, 6, 7, 8]
P = {k: (2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k])) for k in NAMES}
P["h2 + h3 + alt"] = P["h2"] + P["h3"] + P["alt"]
R = {k: (W[np.ix_(RD, o)] @ v).T for k, v in P.items()}                 # h[:, o] @ R[k] = part of pre-activation (N x 5)
wr = w[RD]
step = lambda h, x: np.maximum(x[:, None] * w + h @ W.T, 0)

one = np.zeros(16); one = np.maximum(w, 0); G = {k: [] for k in R}; tot = []
for a in range(1, 11):                                                  # state after a single 1 that is a steps old when the next input comes
    for k in R:
        G[k].append(-(one[o] @ R[k]) / wr)
    tot.append(-(W[RD] @ one) / wr); one = np.maximum(W @ one, 0)
G = {k: np.array(v) for k, v in G.items()}; tot = np.array(tot)

rows = {k: [] for k in R}; info = []
for t in (3, 4, 5, 6, 7, 8, 9):
    X = sample(30_000, seed=1500 + t)[:, :t]; h = np.zeros((len(X), 16))
    for s in range(t):
        h = step(h, X[:, s])
    q = np.sort(X, 1); M, S = q[:, -1], q[:, -2]; k_ = S > 0.2 * M; a = t - X.argmax(1)
    info.append(np.c_[M, S, a][k_])
    for k in R:
        rows[k].append((-(h[:, o] @ R[k]) / wr)[k_])
M, S, a = np.concatenate(info).T; a = a.astype(int); sh = {k: np.concatenate(v) / M[:, None] for k, v in rows.items()}
out = [f"(1) rms of each mode's share of the threshold, units of M; n = {len(M):,} states, S > 0.2 M;   neurons {RD}"]
for k in R:
    out.append(f"    {k:14s} rms {np.round(np.sqrt((sh[k] ** 2).mean(0)), 3)}   sd {np.round(sh[k].std(0), 3)}")
out += ["", "(2) after a single 1, by its age a = 1..9: total p_n(a), and the shares of clock, short clock, transient"]
for i, n in enumerate(RD):
    out.append(f"    neuron {n}: total {np.round(tot[:9, i], 2)}")
    for k in ("clock", "short", "trans"):
        out.append(f"              {k:6s}{np.round(G[k][:9, i], 2)}")
out += ["", "(3) variance of the share / M left by (M - S) g(a), nothing fitted | plus c S, c fitted"]
for k in ("clock", "short", "trans", "h2 + h3 + alt"):
    line = []
    for i in range(5):
        y = sh[k][:, i]; lead = (1 - S / M) * G[k][a - 1, i]; c = np.sum((y - lead) * S / M) / np.sum((S / M) ** 2)
        line.append(f"{n_ if (n_ := RD[i]) else ''}: {np.var(y - lead) / np.var(y):.2f} | {np.var(y - lead - c * S / M) / np.var(y):.2f} (c {c:+.2f})")
    out.append(f"    {k:14s} " + "   ".join(line))

N = 100_000; X = sample(N, seed=1520); y = np.argsort(X, 1)[:, -2]


def run(hide=None, part="all"):
    h = np.zeros((N, 16))
    for t in range(10):
        pre = X[:, t, None] * w + h @ W.T; new = np.maximum(pre, 0)
        if hide is not None and t > 0:
            gone = h[:, o] @ R[hide]
            if part != "all":
                q = np.sort(X[:, :t], 1); m1, m2 = np.maximum(q[:, -1], 0), np.maximum(q[:, -2], 0) if t > 1 else 0 * q[:, -1]
                lead = -(m1 - m2)[:, None] * G[hide][t - X[:, :t].argmax(1) - 1] * wr
                gone = lead if part == "lead" else gone - lead
            seen = pre[:, RD] - gone
            new[:, 4] = np.maximum(seen[:, 0], 0); new[:, RD[1:]] = pre[:, RD[1:]] + np.maximum(-seen[:, 1:], 0)
        h = new
    return (h @ U.T).argmax(1)


base = run(); out += ["", f"(4) hide one mode from the clipping of neurons 1, 6, 7, 8, 4; {N:,} sequences, real network {np.mean(base == y):.3f}"]
for k in ("short", "trans", "h2 + h3 + alt", "clock", "echo"):
    b = run(k); out.append(f"    {k:14s} accuracy {np.mean(b == y):.3f}, answers changed {np.mean(b != base):.3f}")
for k in ("short", "trans"):
    for part, lab in (("lead", "only its lead part"), ("rest", "all but its lead part")):
        b = run(k, part); out.append(f"    {k:6s} {lab:22s} accuracy {np.mean(b == y):.3f}, answers changed {np.mean(b != base):.3f}")
txt = "\n".join(out); print(txt); (HERE / "runner_second_reader.txt").write_text(txt + "\n", encoding="utf-8")
