"""Juniper, 2026-12-30.  Attack on Runner's jobs table (runner_jobs.txt), written without opening runner_jobs.py beyond its docstring.

Runner: take one group of modes from history B (= A with the two largest inputs exchanged), the rest from A.  'Now' (which
input is named) follows the list (short clock, 2nd, 3rd harmonic, alternating): 0.90.  'Then' (which is named after a next
input of 1.5 M) follows the pointer (clock): 1.00.  Everything else under 0.03.
My attack: the two probes are the two ends.  A next input of 0 passes no threshold and one of 1.5 M passes all of them.
In between, the comparators' thresholds (set by the pointer) decide which marks are written, and they must fit the list.
Probes here, after 9 inputs (calm: top two at least 2 steps old, no pulse neuron active, S > 0.2 M):
   next input 0 | S + u (M - S), u = 0.25, 0.5, 0.75 | c M, c = 1.02, 1.05, 1.25, 1.5
In A and in B alike the right answer to an in-between input is that input itself (the new runner-up), so every miss after a
transplant is interference between the groups, not a job that moved.
Guesses written before running: Runner's two numbers reproduce (0.90, 1.00).  With only the pointer from B the in-between
input is named in under 75% (intact: over 93%); with only the list from B also under 75%.  At 1.05 M the pointer alone gives
B's answer in under 80%.
Second attack: the same pairs when the runner-up of A is only one step old (so neuron 5 is active): 'now' with the list from B.
Output: juniper_43_jobs_attack.txt
"""
import sys

import numpy as np

from juniper_levels import HERE, U, W, sample, step, w
import modes as md

ORD = md.ORD


def proj(names):
    Q = np.zeros((16, 16))
    for nm in names:
        Pm = np.outer(md.RIGHT[nm], md.LEFT[nm])
        Q[np.ix_(ORD, ORD)] += 2 * Pm.real if md.IS_COMPLEX[nm] else Pm.real
    return Q


GROUPS = {"values": ["level", "runner"], "pointer": ["clock"], "list": ["short", "h2", "h3", "alt"], "newest": ["trans", "echo"]}
Q = {g: proj(v) for g, v in GROUPS.items()}
T = 9
X = sample(120_000, seed=1340)[:, :T]
n = len(X); idx = np.arange(n)
order = np.argsort(-X, 1)
pm, ps = order[:, 0], order[:, 1]
M, S = X[idx, pm], X[idx, ps]
XB = X.copy(); XB[idx, pm], XB[idx, ps] = S, M


def run(Z):
    h = np.zeros((len(Z), 16))
    for t in range(T):
        h = step(h, Z[:, t])
    return h


hA, hB = run(X), run(XB)
quiet = (hA[:, [4, 5, 9]].max(1) == 0) & (hB[:, [4, 5, 9]].max(1) == 0)
out = []
P = out.append


def table(sel, title):
    P(title + f"  ({sel.sum()} pairs)")
    a, b = hA[sel], hB[sel]
    m_, s_, pM, pS = M[sel], S[sel], pm[sel], ps[sel]
    probes = [("next input 0", np.zeros(sel.sum()), pS, pM)] + \
             [(f"S + {u} (M - S)", s_ + u * (m_ - s_), np.full(sel.sum(), 9), np.full(sel.sum(), 9)) for u in (0.25, 0.5, 0.75)] + \
             [(f"{c} M", c * m_, pM, pS) for c in (1.02, 1.05, 1.25, 1.5)]
    sets = [("nothing (A)", [])] + [(f"only {g}", [g]) for g in GROUPS] + [("pointer + list", ["pointer", "list"]), ("all four (B but for the pulse neurons)", list(GROUPS))]
    P(f"   {'taken from B':40s}" + "".join(f"{p[0]:>22s}" for p in probes))
    P(f"   {'':40s}" + "".join(f"{'as A | as B | newest':>22s}" if i == 0 or i > 3 else f"{'newest | A max | A 2nd':>22s}" for i in range(len(probes))))
    for name, gs in sets:
        h = a + sum((b - a) @ Q[g].T for g in gs) if gs else a
        line = f"   {name:40s}"
        for i, (pn, x, ansA, ansB) in enumerate(probes):
            ans = (step(np.maximum(h, 0), x) @ U.T).argmax(1)
            if i == 0 or i > 3:
                line += f"   {np.mean(ans == ansA):.2f} | {np.mean(ans == ansB):.2f} | {np.mean(ans == 9):.2f}"
            else:
                line += f"   {np.mean(ans == 9):.2f} | {np.mean(ans == pM):.2f} | {np.mean(ans == pS):.2f}"
        P(line)
    P("")


calm = quiet & (S > 0.2 * M) & (np.maximum(pm, ps) <= T - 3)
table(calm, "Calm pairs (both top inputs at least 2 steps old, no pulse).  B = A with the two largest exchanged.")
young = (S > 0.2 * M) & (ps == T - 2) & (pm <= T - 4)
table(young, "Second attack: the runner-up of A is one step old (so neuron 5 is active in A), the maximum at least 3; pulse neurons stay A's.")
txt = "\n".join(out)
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
(HERE / "juniper_43_jobs_attack.txt").write_text(txt + "\n", encoding="utf-8")
