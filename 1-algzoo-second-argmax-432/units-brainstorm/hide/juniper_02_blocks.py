"""Juniper, 2026-12-30 (units brainstorm). Is the network a cascade: a core that reads almost only itself,
and satellites that read the core and each other?

Guess written before running:
  core (non-pulse) = neurons 1, 6, 7, 8, 2.   satellites = 0, 3, 10, 11, 12, 13, 14, 15.
  The eigenvalues of W on the core block alone are close to level, clock (pair), transient, echo (5 numbers);
  those of W on the satellite block alone are close to runner, short clock, second harmonic, third harmonic,
  alternating (8 numbers).  If so the modes of the whole resting map are (nearly) block modes, the clock's reading
  vector sits on the core, and the runner mode is the satellites' slowest mode.
The guess fails if the block spectra look nothing like the full spectrum, or if the feedback satellites -> core
changes the eigenvalues by a lot.
Output: juniper_02_blocks.txt
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w   # noqa: E402
from modes import LAM, LEFT, NAMES, RIGHT   # noqa: E402

out = []
P = out.append


def spec(idx):
    lam = np.linalg.eigvals(W[np.ix_(idx, idx)])
    lam = lam[np.argsort(-np.abs(lam))]
    return lam


def fmt(lam):
    s = []
    for l in lam:
        if l.imag < -1e-12:
            continue
        if abs(l.imag) > 1e-9:
            s.append(f"{abs(l):.3f}@{np.degrees(np.angle(l)):.1f}deg(pair)")
        else:
            s.append(f"{l.real:+.3f}")
    return "  ".join(s)


CORE = [1, 6, 7, 8, 2]
SAT = [0, 3, 10, 11, 12, 13, 14, 15]
P("full resting map (13 non-pulse neurons): " + fmt(spec(ORD)))
P("core block  {1,6,7,8,2}:                " + fmt(spec(CORE)))
P("comparators {1,6,7,8}:                  " + fmt(spec([1, 6, 7, 8])))
P("satellite block {0,3,10..15}:           " + fmt(spec(SAT)))
P("")

# the cascade with one direction of coupling removed
A = W[np.ix_(ORD, ORD)].copy()
o = list(ORD)
ic = [o.index(n) for n in CORE]
isat = [o.index(n) for n in SAT]
A1 = A.copy(); A1[np.ix_(ic, isat)] = 0      # no feedback satellites -> core
A2 = A.copy(); A2[np.ix_(isat, ic)] = 0      # no drive core -> satellites
P("feedback satellites -> core removed:    " + fmt(np.linalg.eigvals(A1)[np.argsort(-np.abs(np.linalg.eigvals(A1)))]))
P("drive core -> satellites removed:       " + fmt(np.linalg.eigvals(A2)[np.argsort(-np.abs(np.linalg.eigvals(A2)))]))
P("")
P(f"size of the coupling blocks (Frobenius norm): core<-core {np.linalg.norm(A[np.ix_(ic, ic)]):.2f}, "
  f"sat<-sat {np.linalg.norm(A[np.ix_(isat, isat)]):.2f}, sat<-core {np.linalg.norm(A[np.ix_(isat, ic)]):.2f}, "
  f"core<-sat {np.linalg.norm(A[np.ix_(ic, isat)]):.2f}")
P("")

# where each mode's pattern (right vector) and reading vector (left vector) sit
P("share of the squared length on the core neurons {1,6,7,8,2}")
P("mode       eigenvalue            pattern (right)   reading vector (left)")
for k in NAMES:
    r, l = RIGHT[k], LEFT[k]
    fr = (np.abs(r[ic]) ** 2).sum() / (np.abs(r) ** 2).sum()
    fl = (np.abs(l[ic]) ** 2).sum() / (np.abs(l) ** 2).sum()
    lam = LAM[k]
    P(f"{k:9s}  {abs(lam):.4f}@{np.degrees(np.angle(lam)):7.2f}   {fr:10.3f}   {fl:15.3f}")
P("")
P("reading vectors (left), entries by neuron; complex modes as |entry|")
P("mode      " + " ".join(f"{n:7d}" for n in CORE + SAT))
for k in NAMES:
    l = LEFT[k]
    v = [l[o.index(n)] for n in CORE + SAT]
    P(f"{k:9s} " + " ".join(f"{(abs(x) if abs(np.imag(x)) > 1e-9 else np.real(x)):7.3f}" for x in v))
P("patterns (right), entries by neuron; complex modes as |entry|")
for k in NAMES:
    r = RIGHT[k]
    v = [r[o.index(n)] for n in CORE + SAT]
    P(f"{k:9s} " + " ".join(f"{(abs(x) if abs(np.imag(x)) > 1e-9 else np.real(x)):7.3f}" for x in v))
P("")

# is {1,6,7,8,2} special among all 5-subsets?  smallest feedback, and closeness of block spectra to the full one
full = np.sort_complex(np.linalg.eigvals(A))


def mismatch(C):
    S = [n for n in ORD if n not in C]
    lam = np.concatenate([np.linalg.eigvals(W[np.ix_(C, C)]), np.linalg.eigvals(W[np.ix_(S, S)])])
    # greedy matching distance between the two spectra
    rest = list(full)
    d = 0.0
    for l in lam:
        j = int(np.argmin([abs(l - f) for f in rest]))
        d += abs(l - rest[j]) ** 2
        rest.pop(j)
    return np.sqrt(d)


res = []
for C in combinations(ORD, 5):
    C = list(C)
    S = [n for n in ORD if n not in C]
    fb = np.linalg.norm(W[np.ix_(C, S)])
    res.append((mismatch(C), fb, C))
res.sort()
P("all 1287 ways to pick 5 of the 13 non-pulse neurons as 'core': spectrum mismatch (block eigenvalues against "
  "the full ones), feedback norm |W[core, rest]|")
for m, fb, C in res[:8]:
    P(f"   mismatch {m:.3f}   feedback {fb:.2f}   core {C}")
rank = [i for i, r in enumerate(res) if r[2] == sorted(CORE)][0]
P(f"   rank of {{1,2,6,7,8}} by mismatch: {rank + 1} of {len(res)}")
res.sort(key=lambda r: r[1])
for m, fb, C in res[:5]:
    P(f"   by feedback: {fb:.2f}  (mismatch {m:.3f})  core {C}")

txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_02_blocks.txt").write_text(txt + "\n", encoding="utf-8")
