"""Runner, 2026-12-14, at Linda's request via Juniper: check the "reads from" and "read by" columns of table 3.

A. Reads from, mode rows.  Exact per step (equation 13): with pre_t = w x_t + W h_(t-1) and h_t = pre_t + c_t,
   c_t = max(-pre_t, 0) (nonzero only for neurons that are off),
     zeta_k(t) = lambda_k zeta_k(t-1)                        carried
               + (l_k . w_N) x_t                             the input
               + (l_k . W[N,p]) h_(t-1)[p], p = 4, 5, 9      each pulse neuron
               + sum over comparators off  l_k[n] c_t[n]     comparators the input switches off
               + sum over other neurons off l_k[n] c_t[n]    other non-pulse neurons that are off
   Share of each source in the step's change Delta_k = zeta_k(t) - lambda_k zeta_k(t-1):
   Re Cov(term, Delta) / Var(Delta) (complex coordinates for the pairs); the shares sum to 1 and do not depend on how
   l_k is scaled.
B. Reads from, pulse rows.  Pre-activation of neuron n split by part of h_(t-1) (nine modes + pulse neurons) and the
   input; share of its variance, over all steps and over the steps on which the neuron fires.  For neuron 9 also by
   single neuron, and how its firing relates to comparators 7, 8 and to a new maximum one step before.
C. Read by, the scores.  At t = 9, S_9 > 0: share of answers changed when a part's piece of the scores is (i) removed,
   (ii) replaced by its mean over states.
Cut-offs: A, B 10% share; C 5% of answers changed.  The thresholds as readers are in Juniper's table 14 (gate_sources2).
Output: table3_check.txt.   Run: python -B table3_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import ORD, U, W, w                                    # noqa: E402
from modes import IS_COMPLEX, LAM, LEFT, NAMES, RIGHT              # noqa: E402

ORD = np.array(ORD); COMP = [1, 6, 7, 8]; PULSE = [4, 5, 9]
OTHER = [n for n in ORD if n not in COMP]
rng = np.random.default_rng(1226)
n = 300_000
X = rng.standard_normal((n, 10))
H = np.zeros((n, 10, 16)); P = np.zeros((n, 10, 16)); h = np.zeros((n, 16))
for t in range(10):
    pre = X[:, t, None] * w + h @ W.T
    h = np.maximum(pre, 0); H[:, t] = h; P[:, t] = pre
Hp = np.concatenate([np.zeros((n, 1, 16)), H[:, :-1]], 1)            # h_(t-1)
C = np.maximum(-P, 0)
out = [f"{n:,} sequences of N(0,1) inputs, all ten steps (seed 1226).", ""]


def cshare(T, D):
    T = T - T.mean(); D = D - D.mean()
    return float(np.real(np.mean(T * np.conj(D))) / np.mean(np.abs(D) ** 2))


# ---------------- A
out.append("A. Reads from (mode rows): share of each source in the step's change of the coordinate, steps t = 1..9")
src_names = ["input", "neuron 4", "neuron 5", "neuron 9", "comparators off", "other non-pulse off"]
out.append(f"{'mode':10s}" + "".join(f"{s:>21s}" for s in src_names))
sl = (slice(None), slice(1, 10))
for k in NAMES:
    l = LEFT[k]; lam = LAM[k]
    z = (H[:, :, ORD] @ l); zp = (Hp[:, :, ORD] @ l)
    D = (z - lam * zp)[sl].ravel()
    lfull = np.zeros(16, complex); lfull[ORD] = l
    terms = {"input": (l @ w[ORD]) * X,
             "neuron 4": (l @ W[ORD, 4]) * Hp[:, :, 4], "neuron 5": (l @ W[ORD, 5]) * Hp[:, :, 5],
             "neuron 9": (l @ W[ORD, 9]) * Hp[:, :, 9],
             "comparators off": C[:, :, COMP] @ lfull[COMP], "other non-pulse off": C[:, :, OTHER] @ lfull[OTHER]}
    assert np.abs(sum(terms.values())[sl].ravel() - D).max() < 1e-8
    out.append(f"{k:10s}" + "".join(f"{cshare(terms[s][sl].ravel(), D):21.3f}" for s in src_names))
out.append("")

# ---------------- B
def parts_of(Hm):
    """parts of states Hm (m, 16): dict part -> (m, 16)"""
    d = {}
    Ho = Hm[:, ORD]
    for k in NAMES:
        p = np.zeros_like(Hm)
        p[:, ORD] = (2 if IS_COMPLEX[k] else 1) * np.real(np.multiply.outer(Ho @ LEFT[k], RIGHT[k]))
        d[k] = p
    for q in PULSE:
        p = np.zeros_like(Hm); p[:, q] = Hm[:, q]; d[f"n{q}"] = p
    return d


Hm = Hp[:, 1:].reshape(-1, 16); Xm = X[:, 1:].ravel(); Pm = P[:, 1:].reshape(-1, 16); Hc = H[:, 1:].reshape(-1, 16)
parts = parts_of(Hm)
assert np.abs(sum(parts.values()) - Hm).max() < 1e-8
groups = {"level": ["level"], "runner": ["runner"], "clock": ["clock"], "tape": ["h2", "alt", "h3", "short"],
          "transient": ["trans"], "echo": ["echo"], "n4": ["n4"], "n5": ["n5"], "n9": ["n9"]}
out.append("B. Reads from (pulse rows): share of each source in the variance of the neuron's pre-activation, steps 1..9;")
out.append("   first line all steps, second line only the steps on which the neuron fires")
out.append(f"{'neuron':10s}{'input':>9s}" + "".join(f"{g:>10s}" for g in groups))
for q in PULSE:
    for lab, sel in (("all", np.ones(len(Xm), bool)), ("fires", Hc[:, q] > 0)):
        y = Pm[sel, q]
        row = [cshare(w[q] * Xm[sel], y)] + [cshare(sum(parts[x][sel] @ W[q] for x in g), y) for g in groups.values()]
        out.append(f"n{q} {lab:6s}" + "".join(f"{v:9.3f}" if i == 0 else f"{v:10.3f}" for i, v in enumerate(row)))
out.append("")
# neuron 9 by single neuron, and what it tracks
pre9 = Pm[:, 9]; f9 = Hc[:, 9] > 0
out.append("   neuron 9 by single neuron of h_(t-1): mean contribution W[9,n] h_(t-1)[n] on steps it fires / does not fire")
for nn in list(range(16)):
    c = W[9, nn] * Hm[:, nn]
    if max(abs(c[f9].mean()), abs(c[~f9].mean())) > 0.2:
        out.append(f"      neuron {nn:2d} (W[9,n] = {W[9, nn]:+.2f}): fires {c[f9].mean():+7.2f}   silent {c[~f9].mean():+7.2f}")
out.append(f"      input (w_9 = {w[9]:+.2f}): fires {(w[9] * Xm)[f9].mean():+7.2f}   silent {(w[9] * Xm)[~f9].mean():+7.2f}")
off78 = (Hm[:, 7] == 0) & (Hm[:, 8] == 0)
run_max = np.maximum(np.maximum.accumulate(X, 1), 0)              # max(0, x_0..x_s)
newmax_prev = np.zeros((n, 10), bool)                                # x_(t-1) above 0 and all earlier inputs
newmax_prev[:, 1] = X[:, 0] > 0
newmax_prev[:, 2:] = X[:, 1:-1] > run_max[:, :-2]
nm = newmax_prev[:, 1:].ravel()
out.append(f"   neuron 9 fires on {f9.mean():.1%} of steps; when it fires, comparators 7 and 8 were both off one step before in "
           f"{off78[f9].mean():.1%}; when both were off, it fires in {f9[off78].mean():.1%}")
out.append(f"   neuron 9 fires in {f9[nm].mean():.1%} of the steps after a new maximum and in {f9[~nm].mean():.1%} of the others;"
           f" {nm[f9].mean():.1%} of its firings follow a new maximum")
for q in (5,):
    fq = Hc[:, q] > 0
    out.append(f"   neuron {q} by single neuron of h_(t-1) (and the input): mean contribution on steps it fires / does not fire")
    for nn in range(16):
        c = W[q, nn] * Hm[:, nn]
        if max(abs(c[fq].mean()), abs(c[~fq].mean())) > 0.5:
            out.append(f"      neuron {nn:2d} (W[{q},n] = {W[q, nn]:+.2f}): fires {c[fq].mean():+7.2f}   silent {c[~fq].mean():+7.2f}")
    out.append(f"      input (w_{q} = {w[q]:+.2f}): fires {(w[q] * Xm)[fq].mean():+7.2f}   silent {(w[q] * Xm)[~fq].mean():+7.2f}")
out.append("")

# ---------------- C
x9 = X; S9 = np.sort(X, 1)[:, -2]
k9 = S9 > 0
h9 = H[k9, 9]
ptab = parts_of(h9)
scores = h9 @ U.T
ans = scores.argmax(1)
true = np.argsort(X[k9], 1)[:, -2]
out.append(f"C. Read by, the scores: final states with S_9 > 0: {k9.sum():,}; accuracy {np.mean(ans == true):.3f}")
out.append("   share of answers changed when the part's piece of the scores is removed | replaced by its mean over states")
cg = {**{g: v for g, v in groups.items()}}
for g, members in cg.items():
    piece = sum(ptab[x] for x in members) @ U.T
    a0 = (scores - piece).argmax(1)
    a1 = (scores - piece + piece.mean(0)).argmax(1)
    out.append(f"      {g:10s} {np.mean(a0 != ans):6.3f} | {np.mean(a1 != ans):6.3f}")
txt = "\n".join(out)
print(txt)
(HERE / "table3_check.txt").write_text(txt + "\n", encoding="utf-8")
