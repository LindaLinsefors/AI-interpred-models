"""Juniper, 2026-12-12.  Which part of the state carries each comparison, before and after an event.

Parts: the nine modes of the resting map (pieces of h on the 13 non-pulse neurons) and the three pulse neurons.
The scores s = U h split exactly into one piece per part.

Events at step te (3..7), on a prefix whose maximum and runner-up are both at least two steps old at te and whose
runner-up is positive ("quiet" before the event):
  A  overtaking:      x_te above the old maximum
  B  new runner-up:   x_te between the old runner-up and the old maximum, neuron 4 silent
The two inputs after the event are 0.  Baseline: the same sequence with x_te = 0 as well.

1. Margins split by part, at te, te+1, te+2, in units of the old maximum (means over events).
2. At te: the change of the margin against the baseline, split by the term of the update rule that made it.
3. Swap test: put the baseline's part into the event state (and the reverse) and read the answer at te and te+2.
4. The worked example of report_v2.md section 7.6 in mode-pulse coordinates.
Output: handover.txt.   Run: python -B handover.py   (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                             # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT            # noqa: E402

ORD = np.array(ORD); P = [4, 5, 9]; COMP = [1, 6, 7, 8]; w4 = w[4]
MODES = ["level", "runner", "clock", "h2", "alt", "h3", "short", "trans", "echo"]
assert set(MODES) == set(NAMES), NAMES
PARTS = MODES + ["pulses"]
TAPE4 = ["h2", "alt", "h3", "short"]
SETS = {"tape (4 modes)": TAPE4, "tape + trans + echo": TAPE4 + ["trans", "echo"], "clock": ["clock"], "runner": ["runner"],
        "level": ["level"], "pulse neurons": ["pulses"]}
FAC = {k: 2 if IS_COMPLEX[k] else 1 for k in MODES}
out = []


def run(X, upto):
    """States after every step 0..upto; shape (n, upto + 1, 16)."""
    h = np.zeros((len(X), 16)); H = []
    for c in range(upto + 1):
        h = np.maximum(X[:, c, None] * w + h @ W.T, 0); H.append(h)
    return np.stack(H, 1)


def state_part(h, k):
    """The part of the state h (n, 16) that belongs to part k, as an (n, 16) array."""
    s = np.zeros_like(h)
    if k == "pulses":
        s[:, P] = h[:, P]
    else:
        s[:, ORD] = FAC[k] * np.real(np.multiply.outer(h[:, ORD] @ LEFT[k], RIGHT[k]))
    return s


def score_pieces(h):
    return {k: state_part(h, k) @ U.T for k in PARTS}


def table(title, cols, rows):
    out.append(title)
    out.append("   " + " " * 22 + "".join(f"{c:>11}" for c in cols))
    for name, vals in rows:
        out.append(f"   {name:<22}" + "".join(f"{v:11.2f}" for v in vals))
    out.append("")


rng = np.random.default_rng(1212)
ROBUST = "robust" in sys.argv        # python -B handover.py robust: a second arm, output handover_robust.txt
acc = {ev: {} for ev in "AB"}                                 # accumulators: sums of per-state values
cnt = {"A": 0, "B": 0}


def add(ev, key, val):
    acc[ev][key] = acc[ev].get(key, 0) + val.sum(0)


for te in range(3, 8):
    X = rng.standard_normal((400_000, 10))
    pre = X[:, :te]
    o = np.argsort(pre, 1)
    pM, pS = o[:, -1], o[:, -2]
    r = np.arange(len(X))
    Mp, Sp, x = pre[r, pM], pre[r, pS], X[:, te]
    quiet = (Sp > 0) & (pM <= te - 2) & (pS <= te - 2)
    Xe = X.copy(); Xe[:, te + 1:] = 0
    if ROBUST:                                               # later inputs and the baseline input drawn between 0 and the old runner-up
        Xe[:, te + 1:te + 3] = rng.uniform(0, 1, (len(X), 2)) * Sp[:, None]
    Xb = Xe.copy(); Xb[:, te] = rng.uniform(0, 1, len(X)) * Sp if ROBUST else 0
    He, Hb = run(Xe, te + 2), run(Xb, te + 2)
    for ev, m in (("A", quiet & (x > Mp)), ("B", quiet & (x > Sp) & (x < Mp) & (He[:, te, 4] == 0))):
        n = int(m.sum()); cnt[ev] += n; i = np.arange(n)
        he, hb, pm, ps, mp, xx = He[m], Hb[m], pM[m], pS[m], Mp[m], x[m]
        for j in range(3):
            tau = te + j
            iM, iS, iN = 9 - (tau - pm), 9 - (tau - ps), 9 - j          # rows of U: old maximum, old runner-up, the event input
            pe, pb = score_pieces(he[:, tau]), score_pieces(hb[:, tau])
            for k in PARTS:
                if ev == "A":
                    add(ev, ("old max - old runner-up", "event", j, k), (pe[k][i, iM] - pe[k][i, iS]) / mp)
                    add(ev, ("old max - old runner-up", "base", j, k), (pb[k][i, iM] - pb[k][i, iS]) / mp)
                    add(ev, ("old max - new max", "event", j, k), (pe[k][i, iM] - pe[k][i, iN]) / mp)
                else:
                    add(ev, ("new - old runner-up", "event", j, k), (pe[k][i, iN] - pe[k][i, iS]) / mp)
                    add(ev, ("new - old runner-up", "base", j, k), (pb[k][i, iN] - pb[k][i, iS]) / mp)
                    add(ev, ("new - max", "event", j, k), (pe[k][i, iN] - pe[k][i, iM]) / mp)
            # swap tests, read at tau = te and te + 2
            if j in (0, 2):
                ages_ok = np.arange(10)[None, :] >= 9 - tau               # rows that belong to inputs so far
                def answer(h):
                    s = np.where(ages_ok, h @ U.T, -np.inf)
                    a = s.argmax(1)
                    return np.stack([a == iM, a == iS, a == iN], 1).astype(float)
                add(ev, ("answer", "event", j), answer(he[:, tau]))
                add(ev, ("answer", "base", j), answer(hb[:, tau]))
                for nm, ks in SETS.items():
                    de = sum(state_part(he[:, tau], k) for k in ks); db = sum(state_part(hb[:, tau], k) for k in ks)
                    add(ev, ("answer", "event state, baseline's " + nm, j), answer(he[:, tau] - de + db))
                    add(ev, ("answer", "baseline state, event's " + nm, j), answer(hb[:, tau] - db + de))
        # cause split at te for the main margin (A: old max - old runner-up; B: new - old runner-up)
        hprev = He[m][:, te - 1]
        theta = hprev @ W[COMP].T / np.abs(w[COMP])
        offc = (np.maximum(xx[:, None] - theta, 0) - np.maximum(-theta, 0)) * np.abs(w[COMP])    # change of the off-term, per comparator
        iA, iB = (9 - (te - pm), 9 - (te - ps)) if ev == "A" else (np.full(n, 9), 9 - (te - ps))
        dU = U[iA][:, ORD] - U[iB][:, ORD]                                                    # (n, 13) readout of the margin
        tot = {k: 0 for k in ("input", "comparators off", "wave neurons clipped", "neuron 4 read directly")}
        for k in MODES:
            g = dU @ RIGHT[k]                                                                 # margin per unit of zeta_k
            lk = LEFT[k]
            dz = (he[:, te][:, ORD] - hb[:, te][:, ORD]) @ lk
            dz_in = (lk @ w[ORD]) * xx
            dz_c = offc @ lk[[list(ORD).index(c) for c in COMP]]
            for nm, d in (("input", dz_in), ("comparators off", dz_c), ("wave neurons clipped", dz - dz_in - dz_c)):
                v = FAC[k] * np.real(d * g) / mp
                tot[nm] = tot[nm] + v
                add(ev, ("cause", nm, k), v)
        add(ev, ("cause", "neuron 4 read directly", "pulses"), (U[iA, 4] - U[iB, 4]) * he[:, te, 4] / mp)
        add(ev, ("comparators off", te), (xx[:, None] > theta).all(1).astype(float)[:, None])
        add(ev, ("n", te), np.ones((n, 1)))

J = ["te", "te + 1", "te + 2"]
for ev, name, margins in (("A", "A. Overtaking (x_te above the old maximum)", ["old max - old runner-up", "old max - new max"]),
                          ("B", "B. New runner-up (x_te between old runner-up and old maximum)", ["new - old runner-up", "new - max"])):
    n = cnt[ev]
    out += [f"===== {name}: {n:,} events =====", ""]
    for mg in margins:
        kinds = ["base", "event"] if (mg, "base", 0, "level") in acc[ev] else ["event"]
        cols = [f"{kd[:4]} {jj}" for kd in kinds for jj in J]
        rows = [(k, [acc[ev][(mg, kd, j, k)] / n for kd in kinds for j in range(3)]) for k in PARTS]
        rows.append(("tape (4 modes)", [sum(acc[ev][(mg, kd, j, k)] for k in TAPE4) / n for kd in kinds for j in range(3)]))
        rows.append(("all parts", [sum(acc[ev][(mg, kd, j, k)] for k in PARTS) / n for kd in kinds for j in range(3)]))
        table(f"1. Margin '{mg}' by part, in units of the old maximum (mean).  base = x_te = 0, event = the real x_te", cols, rows)
        if len(kinds) == 2:
            d = lambda ks, j: sum(acc[ev][(mg, "event", j, k)] - acc[ev][(mg, "base", j, k)] for k in ks) / n
            rows = [(k, [d([k], j) for j in range(3)]) for k in PARTS] + [("tape (4 modes)", [d(TAPE4, j) for j in range(3)]),
                                                                          ("all parts", [d(PARTS, j) for j in range(3)])]
            table(f"1b. The same margin, event minus baseline (what the input x_te changed)", J, rows)
    causes = ["input", "comparators off", "wave neurons clipped"]
    rows = [(k, [acc[ev][("cause", c, k)] / n for c in causes]) for k in MODES]
    rows.append(("tape (4 modes)", [sum(acc[ev][("cause", c, k)] for k in TAPE4) / n for c in causes]))
    rows.append(("all modes", [sum(acc[ev][("cause", c, k)] for k in MODES) / n for c in causes]))
    table(f"2. Change of the margin '{margins[0]}' at te against the baseline, by part (rows) and by term of the update rule (columns)", causes, rows)
    out.append(f"   neuron 4 read directly: {acc[ev][('cause', 'neuron 4 read directly', 'pulses')] / n:.2f}")
    out.append("")
    for j in (0, 2):
        keys = [k for k in acc[ev] if k[0] == "answer" and k[2] == j]
        table(f"3. Answer read at te + {j}: share naming the old maximum / the old runner-up / the event input",
              ["old max", "old r-up", "event x"], [(k[1][:22] if len(k[1]) <= 22 else k[1], acc[ev][k] / n) for k in keys])

# long row names were cut by the table; print them again in full
out.append("(row names of block 3 in full: 'event state, baseline's <part>' and 'baseline state, event's <part>', parts in the order "
           + ", ".join(SETS) + ")")
out.append("")

# 4. worked example
x = np.array([[0.8, -0.5, 0.3, 1.2, -1.0, 0.9, -0.7, 1.6, -0.2, 0.4]])
H = run(x, 9)[0]
out.append("4. Worked example x = " + " ".join(f"{v:g}" for v in x[0]))
out.append("   t    x_t   M_t   S_t | level  runner  |clock|  phase | h[4]   h[5]   h[9] | top score | top of tape piece (inputs >= 2 old) | top of six-mode piece")
for t in range(10):
    h = H[t][None]
    z = {k: (h[:, ORD] @ LEFT[k])[0] / w4 for k in MODES}
    srt = np.sort(x[0, :t + 1])
    s = (h @ U.T)[0]
    def top(v, amin):
        ok = [p for p in range(t + 1) if t - p >= amin]
        return f"x{max(ok, key=lambda p: v[9 - (t - p)])}" if ok else " -"
    tape = sum(state_part(h, k) for k in TAPE4)[0] @ U.T
    six = sum(state_part(h, k) for k in TAPE4 + ["trans", "echo"])[0] @ U.T
    out.append(f"   {t}  {x[0, t]:5.1f} {srt[-1]:5.1f} {(srt[-2] if t else np.nan):5.1f} | {z['level'].real:5.2f}  {z['runner'].real:6.2f}  {abs(z['clock']):6.2f}  {np.degrees(np.angle(z['clock'])):5.0f}"
               f" | {H[t, 4]:5.2f}  {H[t, 5]:5.2f}  {H[t, 9]:5.2f} |    {top(s, 0)}     |   {top(tape, 2)}   |   {top(six, 2)}")
(HERE / ("handover_robust.txt" if ROBUST else "handover.txt")).write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
