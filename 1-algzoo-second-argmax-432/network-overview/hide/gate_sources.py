"""Juniper, 2026-12-12.  Which part of the previous state does each neuron's on/off threshold read?

The update is  h_t = ReLU(pre_t),  pre_t = w x_t + W h_(t-1).  For a non-pulse neuron n write
    h_t[n] = pre_t[n] + [-pre_t[n]]_+ ,
the linear part (which carries every mode forward) plus the correction when the neuron is switched off.  For a pulse
neuron h_t[n] = [pre_t[n]]_+.  The bracket is where a threshold is applied.

Intervention (source part k, target neurons G), at every step of the sequence:
    inside the brackets of the neurons in G, the share of pre_t that comes from part k of h_(t-1) is
        zero:      removed;
        resample:  replaced by the same share taken from another random sequence at the same step.
The linear part is left alone, so every mode is still carried forward as before; only the on/off decisions of G (and
the sizes of what they add when off, or of the pulse) lose their view of part k.  Non-pulse activations can become
negative under the intervention (a counterfactual, not a state the network visits).

Read out: accuracy on the task, and share of answers that differ from the untouched network's.

Predictions written before the first run (so they can fail):
  comparators: level and clock essential; runner small (under 3% of answers); tape a few %; pulse neurons large
               (one step after an event they set the thresholds).
  neuron 4:    level and clock large, everything else small.
  neuron 5:    runner and level large (its threshold is about 0.75 S, equation 11 of the report); tape small.
  wave:        tape noticeable (the earlier tape investigation: the tape feeds back through neurons 3, 15, 13, 14).
Output: gate_sources.txt.   Run: python -B gate_sources.py   (about 1 min)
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

# 16 x 16 projectors: part_k(h) = h @ PROJ[k].T
PROJ = {}
for k in MODES:
    m = np.zeros((16, 16))
    m[np.ix_(ORD, ORD)] = (2 if IS_COMPLEX[k] else 1) * np.real(np.outer(RIGHT[k], LEFT[k]))
    PROJ[k] = m
for p in PULSE:
    m = np.zeros((16, 16)); m[p, p] = 1; PROJ[f"neuron {p}"] = m
assert np.abs(sum(PROJ.values()) - np.eye(16)).max() < 1e-9

SOURCES = {"level": ["level"], "runner": ["runner"], "clock": ["clock"],
           "tape (4 modes)": ["h2", "alt", "h3", "short"], "  short clock": ["short"], "  second harmonic": ["h2"],
           "  third harmonic": ["h3"], "  alternating": ["alt"],
           "transient": ["trans"], "echo": ["echo"],
           "pulse neurons": ["neuron 4", "neuron 5", "neuron 9"], "  neuron 4": ["neuron 4"], "  neuron 5": ["neuron 5"],
           "  neuron 9": ["neuron 9"]}
TARGETS = {"neuron 4": [4], "neuron 5": [5], "neuron 9": [9], "comparators": COMP, "wave neurons": WAVE,
           "all 16": list(range(16))}

n = 200_000
rng = np.random.default_rng(1214)
X = rng.standard_normal((n, 10))
PERM = rng.permutation(n)
truth = np.argsort(X, 1)[:, -2]


def run_cut(src, tgt, resample):
    S = sum(PROJ[k] for k in src) if src else np.zeros((16, 16))
    tgt = np.array(tgt); is_pulse = np.isin(tgt, PULSE)
    h = np.zeros((n, 16)); neg = 0.0
    for c in range(10):
        pre = X[:, c, None] * w + h @ W.T
        d = (h @ S.T) @ W[tgt].T                                # part k's share of pre at the targets
        pre2 = pre[:, tgt] + ((d[PERM] if resample else 0) - d)
        hn = np.maximum(pre, 0)
        hn[:, tgt] = np.where(is_pulse, np.maximum(pre2, 0), pre[:, tgt] + np.maximum(-pre2, 0))
        h = hn
        neg = max(neg, (h.min(1) < -1e-9).mean())
    return h, neg


h0, _ = run_cut([], [0], False)
ans0 = (h0 @ U.T).argmax(1)
hchk = np.zeros((n, 16))
for c in range(10):
    hchk = np.maximum(X[:, c, None] * w + hchk @ W.T, 0)
out = [f"{n} sequences of N(0,1) inputs, seed 1214.  Untouched network: accuracy {np.mean(ans0 == truth):.4f}"
       f"   (check of the rewritten update against the plain one: {np.abs(h0 - hchk).max():.1e})", ""]

for resample in (False, True):
    out.append("=" * 118)
    out.append(("RESAMPLE: part k's share of the threshold taken from another random sequence" if resample else
                "ZERO: part k's share of the threshold removed"))
    out.append("entries: share of answers that differ from the untouched network's | accuracy")
    out.append(f"{'source part k':20s}" + "".join(f"{t:>16s}" for t in TARGETS))
    for sname, src in SOURCES.items():
        row = f"{sname:20s}"
        for tname, tgt in TARGETS.items():
            h, neg = run_cut(src, tgt, resample)
            a = (h @ U.T).argmax(1)
            row += f"   {np.mean(a != ans0):5.3f} | {np.mean(a == truth):5.3f}"
        out.append(row)
    out.append("")

txt = "\n".join(out)
print(txt)
(HERE / "gate_sources.txt").write_text(txt + "\n", encoding="utf-8")
