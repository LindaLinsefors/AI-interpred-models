"""Juniper, 2026-12-12.  Follow-up to gate_sources.py after Runner's review of it (three fixes Runner proposed).

Same intervention as gate_sources.py: inside the on/off brackets of the target neurons G, the share of the
pre-activation that comes from part k of the previous state is replaced by the same share taken from another sequence
(the donor) at the same step.  The linear part of the update is left alone.

1. SCALE.  The network is positively homogeneous, so a donor with larger inputs brings a larger share for a reason that
   has nothing to do with part k's content.  Here the donor's state is multiplied by
       (recipient's maximum so far) / (donor's maximum so far)
   at each step (maxima of x_0..x_(t-1); when either is not positive, the ratio of the two states' lengths is used).
   The rescaled donor state is a state the network really visits (for the rescaled donor sequence).
2. REFERENCE.  Control: instead of part k's change, a change of the previous state of the same length in a random
   direction, fed into the same brackets: isotropic over the 13 non-pulse neurons when part k is a mode (or several),
   over the pulse neurons concerned when part k is pulse neurons.  "How many answers change for a change of this size
   that is not about part k".  (First run, isotropic over all 16 neurons: tape -> comparators 0.844, see the report's
   notes; the pulse neurons' columns of W are large, so that version overstated the reference for modes.)
3. ONE STEP.  The intervention at one step t only, tabulated by the age of the maximum (and by the steps since the
   last event) in the state h_(t-1) whose share is replaced.
   Prediction (Runner's, from the tape's share of the comparator thresholds, large only at e = 2): for tape ->
   comparators most changed answers come from steps where the maximum of h_(t-1) is 0 or 1 steps old.
   My guess before running: the same, plus a second contribution where the runner-up is 0-1 steps old.

Output: gate_sources2.txt.   Run: python -B gate_sources2.py   (a few minutes)
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                             # noqa: E402
from modes import IS_COMPLEX, LEFT, NAMES, RIGHT            # noqa: E402

ORD = np.array(ORD); PULSE = [4, 5, 9]; COMP = [1, 6, 7, 8]; WAVE = [0, 2, 3, 10, 11, 12, 13, 14, 15]
MODES = ["level", "runner", "clock", "h2", "alt", "h3", "short", "trans", "echo"]
assert set(MODES) == set(NAMES)

PROJ = {}
for k in MODES:
    m = np.zeros((16, 16))
    m[np.ix_(ORD, ORD)] = (2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k]))
    PROJ[k] = m
for p in PULSE:
    m = np.zeros((16, 16)); m[p, p] = 1; PROJ[f"neuron {p}"] = m
assert np.abs(sum(PROJ.values()) - np.eye(16)).max() < 1e-9

SOURCES = {"level": ["level"], "runner": ["runner"], "clock": ["clock"],
           "tape (4 modes)": ["h2", "alt", "h3", "short"], "transient": ["trans"], "echo": ["echo"],
           "pulse neurons": ["neuron 4", "neuron 5", "neuron 9"]}
TARGETS = {"neuron 4": [4], "neuron 5": [5], "comparators": COMP, "other nine": WAVE}

n = 200_000
rng = np.random.default_rng(1215)
X = rng.standard_normal((n, 10))
PERM = rng.permutation(n)
truth = np.argsort(X, 1)[:, -2]
NOISE = [np.random.default_rng(7000 + c).standard_normal((n, 16)) for c in range(10)]
for g in NOISE:
    g /= np.linalg.norm(g, axis=1, keepdims=True)

# maximum of x_0..x_(c-1), positive part (column c; column 0 unused)
MSO = np.zeros((n, 10))
MSO[:, 1:] = np.maximum(np.maximum.accumulate(X, 1)[:, :-1], 0)


def run_cut(src, tgt, mode, steps=range(10)):
    """mode: 'resample' (donor's share as is), 'rescaled' (donor rescaled to the recipient's maximum so far),
    'random' (a change of the same length as the rescaled one, in a random direction)."""
    S = sum(PROJ[k] for k in src)
    tgt = np.array(tgt); is_pulse = np.isin(tgt, PULSE)
    sub = np.zeros(16)                                            # coordinates the random direction may use
    sub[[int(k.split()[1]) for k in src] if src[0].startswith("neuron") else ORD] = 1
    h = np.zeros((n, 16)); fb = []
    for c in range(10):
        pre = X[:, c, None] * w + h @ W.T
        hn = np.maximum(pre, 0)
        if c in steps and c > 0:
            hd = h[PERM]
            if mode != "resample":
                ok = (MSO[:, c] > 0) & (MSO[PERM, c] > 0)
                ln, ld = np.linalg.norm(h, axis=1), np.linalg.norm(hd, axis=1)
                r = np.where(ok, MSO[:, c] / np.where(ok, MSO[PERM, c], 1), np.where(ld > 0, ln / np.where(ld > 0, ld, 1), 0))
                hd = hd * r[:, None]; fb.append(1 - ok.mean())
            dh = (hd - h) @ S.T                                   # change of the previous state, part k only
            if mode == "random":
                g = NOISE[c] * sub
                dh = g / np.linalg.norm(g, axis=1, keepdims=True) * np.linalg.norm(dh, axis=1, keepdims=True)
            pre2 = pre[:, tgt] + dh @ W[tgt].T
            hn[:, tgt] = np.where(is_pulse, np.maximum(pre2, 0), pre[:, tgt] + np.maximum(-pre2, 0))
        h = hn
    return h, (np.mean(fb) if fb else 0.0)


h0 = np.zeros((n, 16))
for c in range(10):
    h0 = np.maximum(X[:, c, None] * w + h0 @ W.T, 0)
ans0 = (h0 @ U.T).argmax(1)
out = [f"{n} sequences of N(0,1) inputs, seed 1215.  Untouched network: accuracy {np.mean(ans0 == truth):.4f}", ""]


def changed(src, tgt, mode, steps=range(10)):
    h, fb = run_cut(src, tgt, mode, steps)
    return (h @ U.T).argmax(1) != ans0, fb


out.append("=" * 110)
out.append("A. ALL STEPS.  Share of answers that differ from the untouched network's.")
out.append("   per cell:  donor as is | donor rescaled to the recipient's maximum so far | random direction of the same length")
out.append(f"{'source part k':18s}" + "".join(f"{t:>23s}" for t in TARGETS))
fbs = []
for sname, src in SOURCES.items():
    row = f"{sname:18s}"
    for tname, tgt in TARGETS.items():
        a, _ = changed(src, tgt, "resample"); b, fb = changed(src, tgt, "rescaled"); cc, _ = changed(src, tgt, "random")
        fbs.append(fb)
        row += f"   {a.mean():5.3f} | {b.mean():5.3f} | {cc.mean():5.3f}"
    out.append(row)
out.append(f"(rescaling used the ratio of state lengths instead of maxima in {np.mean(fbs):.3f} of (sequence, step) pairs)")
out.append("")

# ages in the state h_(c-1) whose share is replaced at step c
order = np.argsort(X, 1)
AM = np.zeros((n, 10), int); ANEW = np.zeros((n, 10), int)
for c in range(2, 10):
    pre = X[:, :c]
    o = np.argsort(pre, 1)
    pM, pS = o[:, -1], o[:, -2]
    AM[:, c] = (c - 1) - pM
    ANEW[:, c] = (c - 1) - np.maximum(pM, pS)

out.append("=" * 110)
out.append("B. ONE STEP t ONLY (t = 2..9), donor rescaled.  Share of answers changed, by what the replaced state h_(t-1) is.")
BINS = [0, 1, 2, 3, 4]
for tname in ("comparators", "neuron 5", "other nine"):
    tgt = TARGETS[tname]
    out.append("")
    out.append(f"target: {tname}")
    out.append(f"{'':18s}{'sum over t':>11s}{'all steps':>10s} | by age of the maximum in h_(t-1): 0, 1, 2, 3, 4+"
               f"{'':6s}| by steps since the last event in h_(t-1): 0, 1, 2, 3, 4+")
    for sname, src in SOURCES.items():
        ch = np.zeros((n, 10), bool)
        for c in range(2, 10):
            ch[:, c], _ = changed(src, tgt, "rescaled", steps=[c])
        allsteps, _ = changed(src, tgt, "rescaled")
        sel = np.zeros((n, 10), bool); sel[:, 2:] = True
        row = f"{sname:18s}{ch.sum() / n:11.3f}{allsteps.mean():10.3f} |"
        for A in (AM, ANEW):
            row += " "
            for b in BINS:
                mk = sel & ((A == b) if b < 4 else (A >= 4))
                row += f" {ch[mk].mean():5.3f}"
            row += "   share of the changes:"
            for b in BINS:
                mk = sel & ((A == b) if b < 4 else (A >= 4))
                row += f" {ch[mk].sum() / max(ch.sum(), 1):4.2f}"
            row += " |"
        out.append(row)
shares = "  ".join(f"{((AM[:, 2:] == b) if b < 4 else (AM[:, 2:] >= 4)).mean():.2f}" for b in BINS)
shares2 = "  ".join(f"{((ANEW[:, 2:] == b) if b < 4 else (ANEW[:, 2:] >= 4)).mean():.2f}" for b in BINS)
out.append("")
out.append(f"share of (sequence, t) pairs in each bin: age of the maximum {shares};  steps since the last event {shares2}")

txt = "\n".join(out)
print(txt)
(HERE / "gate_sources2.txt").write_text(txt + "\n", encoding="utf-8")
