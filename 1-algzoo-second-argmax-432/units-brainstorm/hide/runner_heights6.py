"""Runner, 2026-12-30 (units brainstorm, round 2). Interventions on the conflicts, and two tables as one bump.

(1) At the step when the later of the top two arrives (and only there), set the comparators to what the slices say,
    c_n = sum_m g_m c_(m,n), i.e. undo the conflict; run on normally.  Predicted BEFORE running (from runner_heights3): the
    tie-break mostly goes; accuracy on quiet states falls from 0.96 to about 0.6-0.7 and the new errors name the maximum.
    Controls: undo the conflicts at the comparators at every OTHER step instead; undo them at neuron 4 / 5 / 9 / wave at the event.
(2) Juniper's k(e, e_S) (rise of old maximum - old runner-up per unit lead at an overtaking) against ONE bump, K (1 - cos(42.75 deg (e - e_S))).
(3) The thresholds rho_n(e): are they the four numbers that make the comparators' votes a hole at age e?
    Solve  U_C c = const - K cos(42.75 deg (a - e))  over ages a = 1..9 for c (least squares), compare c_n / |w_n| with rho_n(e).
Output: runner_heights6.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mechanistic-report" / "hide"))
from common import U, W, sample, w                                      # noqa: E402

C, WV = [1, 6, 7, 8], [0, 2, 3, 10, 11, 12, 13, 14, 15]
N = 100_000
X = sample(N, seed=1306); R = np.arange(N)
od = np.argsort(-X, 1); V = np.maximum(np.take_along_axis(X, od, 1), 0)
g = V - np.concatenate([V[:, 1:], np.zeros((N, 1))], 1); rank = np.argsort(od, 1)
pM, pS = od[:, 0], od[:, 1]; M, S = X[R, pM], X[R, pS]
quiet = (S > 0) & (pM < 8) & (pS < 8); later = np.maximum(pM, pS)
came, was = quiet & (pS > pM), quiet & (pS < pM)


def run(neurons=(), when="event"):
    """Undo the conflicts at `neurons` at the event step, at the other steps, or never."""
    h = np.zeros((N, 16)); nn = np.array(neurons, int)
    hm = np.zeros((10, N, 16))
    for t in range(10):
        pre = X[:, t, None] * w + h @ W.T; D = pre > 0
        h = np.maximum(pre, 0)
        fix = np.zeros((N, 16))
        for m in range(10):
            # every slice runs on its own; the conflict of this step is computed from slice pre-activations rescaled to the real state
            pm = (rank[:, t] <= m)[:, None] * w + hm[m] @ W.T
            fix += g[:, [m]] * (D.astype(float) - (pm > 0)) * pm
            hm[m] = np.maximum(pm, 0)
        if len(nn):
            k = (t == later) if when == "event" else (t != later)
            h[np.ix_(k, nn)] -= fix[np.ix_(k, nn)]                       # fix <= 0: raises the neuron to the slices' value
    return h


out = [f"(1) {N:,} sequences, seed 1306, quiet final states: right answers | names the maximum, by which of the top two came later"]
for lab, a in (("network", ((), "event")), ("comparators, conflict undone at the event step only", (C, "event")),
               ("comparators, conflict undone at every other step", (C, "other")), ("neuron 4 at the event step", ([4], "event")),
               ("neurons 5 and 9 at the event step", ([5, 9], "event")), ("wave neurons at the event step", (WV, "event"))):
    s = run(*a) @ U.T; an = s.argmax(1)
    mg = (s[R, pM] - s[R, pS]) / M
    out.append(f"   {lab:55s} came second {np.mean((an == pS)[came]):.3f} | {np.mean((an == pM)[came]):.3f}   overtaken {np.mean((an == pS)[was]):.3f} | {np.mean((an == pM)[was]):.3f}"
               f"    margin of the maximum {mg[came].mean():+5.1f}, {mg[was].mean():+5.1f}")
om = np.deg2rad(42.75)
J = np.array([[np.nan, 18.1, 57.5, 118.2, 158.1, 142.0], [24.6, np.nan, 14.9, 74.1, 139.0, 174.1], [67.1, 20.8, np.nan, 29.6, 91.3, 153.2],
              [96.9, 50.1, 18.3, np.nan, 32.8, 94.5], [113.8, 87.1, 58.5, 25.7, np.nan, 25.7], [130.8, 130.2, 110.5, 69.0, 25.8, np.nan]])
e = np.arange(2, 8); P = 1 - np.cos(om * (e[:, None] - e[None])); k = ~np.isnan(J)
K = (P[k] @ J[k]) / (P[k] @ P[k])
out += ["", f"(2) k(e, e_S) = K (1 - cos(42.75 deg (e - e_S))): best K = {K:.1f}, correlation {np.corrcoef(P[k], J[k])[0, 1]:.3f}, rms error {np.sqrt(np.mean((K * P[k] - J[k]) ** 2)):.1f} (table's sd {J[k].std():.1f});"
        f" with K = 66 (the lone mark's bump) rms error {np.sqrt(np.mean((66 * P[k] - J[k]) ** 2)):.1f}"]
for i in range(6):
    out.append(f"   e = {e[i]}: " + " ".join("     . " if np.isnan(x) else f"{x:6.1f} " for x in K * P[i] + 0 * J[i]) + " | " + " ".join("     . " if np.isnan(x) else f"{x:6.1f} " for x in J[i]))
# (3)
h = np.zeros((1, 16)); rho = np.zeros((10, 4)); wave = np.zeros((10, 10))
Us = U[::-1]
for t in range(10):
    h = np.maximum((1.0 if t == 0 else 0.0) * w + h @ W.T, 0)
    rho[t] = h[0, C] / -w[C]; wave[t] = Us[:, WV] @ h[0, WV]              # state when the lone mark is t old, input 0
out += ["", "(3) comparators' values for a lone mark of age e, from 'the votes must make a hole at e' | actual"]
a = np.arange(1, 10)
for ee in range(2, 10):
    G = np.concatenate([Us[1:, C] * -w[C], -np.ones((9, 1))], 1)
    amp = 60.0
    y = -amp * np.cos(om * (a - ee))
    co = np.linalg.lstsq(G, y, rcond=None)[0]
    y2 = -(wave[ee][1:] - wave[ee][1:].mean()); co2 = np.linalg.lstsq(G, y2, rcond=None)[0]
    sh = rho[ee].mean()
    out.append(f"   e = {ee}: cosine hole {np.round(co[:4] - co[:4].mean(), 2)}   mirror of the wave neurons' votes {np.round(co2[:4] - co2[:4].mean(), 2)}   actual {np.round(rho[ee] - sh, 2)}   (mean {sh:.2f})")
txt = "\n".join(out)
print(txt)
(HERE / "runner_heights6.txt").write_text(txt + "\n", encoding="utf-8")
