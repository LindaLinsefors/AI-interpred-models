"""Runner, 2026-12-30. All mistakes in one table: what the last input is, how often that happens, how often the answer is then wrong, and the resolution = how close the competitor has to be.
gap = distance in M between the right input and the nearest rival (S - T to the third, M - S to the maximum).   Output: runner_mistakes_resolution.txt"""
import sys

import numpy as np

from runner_mist_common import HERE, U, run, sample

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2310; N = 1_500_000; X = sample(N, seed=SEED)[:, :10]; od = np.argsort(-X, 1); srt = np.take_along_axis(X, od, 1); a = (run(X) @ U.T).argmax(1); bad = a != od[:, 1]; R = np.arange(N); rank = np.argsort(od, 1); q = rank[R, a]; last = rank[:, 9]; M, S, T = srt[:, 0], srt[:, 1], srt[:, 2]; pos = S > 0
gT, gM = (S - np.maximum(T, 0)) / M, (M - S) / M; near = np.minimum(gT, gM); out = [f"{N:,} sequences, accuracy {1 - bad.mean():.4f}; shares are of all {bad.sum():,} mistakes", f"fewer than two positive inputs: {np.mean(~pos[bad]):.3f} of the mistakes", ""]
out.append(f"{'last input is':16s} {'of sequences':>12s} {'wrong':>6s} {'of mistakes':>11s} | {'named: third':>12s} {'maximum':>8s} {'smaller':>8s} {'last itself':>11s} | wrong at distance to the nearest rival {'< .01':>7s} {'.01-.02':>8s} {'.02-.05':>8s} {'.05-.1':>7s} {'.1-.2':>6s} {'> .2':>6s}")
for nm, k in (("the maximum", pos & (last == 0)), ("the runner-up", pos & (last == 1)), ("the third", pos & (last == 2)), ("smaller", pos & (last > 2)), ("all", pos)):
    b = k & bad; f = lambda lo, hi: bad[k & (near >= lo) & (near < hi)].mean()
    out.append(f"{nm:16s} {k.mean():12.3f} {bad[k].mean():6.3f} {b.sum() / bad.sum():11.3f} | {np.mean(q[b] == 2):12.2f} {np.mean(q[b] == 0):8.2f} {np.mean(q[b] > 2):8.2f} {np.mean(a[b] == 9):11.2f} | {'':38s} {f(0, .01):7.3f} {f(.01, .02):8.3f} {f(.02, .05):8.3f} {f(.05, .1):7.3f} {f(.1, .2):6.3f} {f(.2, 9):6.3f}")
b = pos & bad; out += ["", "share of the mistakes with S > 0 in which the nearest rival is closer than:  " + ",  ".join(f"{c} M: {np.mean(near[b] < c):.2f}" for c in (.01, .02, .05, .1, .2)) + f"   (of all sequences: {', '.join(f'{np.mean(near[pos] < c):.2f}' for c in (.01, .02, .05, .1, .2))})"]
far = b & (near >= .1); out.append(f"the {far.sum():,} mistakes ({far.sum() / bad.sum():.3f}) with no rival within 0.1 M: last input the maximum {np.mean(last[far] == 0):.2f}, the runner-up {np.mean(last[far] == 1):.2f}, the third {np.mean(last[far] == 2):.2f}, smaller {np.mean(last[far] > 2):.2f};  S / M median {np.median((S / M)[far]):.2f};  named: third {np.mean(q[far] == 2):.2f}, maximum {np.mean(q[far] == 0):.2f}, smaller {np.mean(q[far] > 2):.2f}")
out.append(f"wrong where no rival is within 0.1 M: {bad[pos & (near >= .1)].mean():.4f} of {np.mean(near[pos] >= .1):.2f} of the sequences;  of the mistakes with a rival within 0.05 M the rival is the third {np.mean((gT <= gM)[b & (near < .05)] & (T > 0)[b & (near < .05)]):.2f}, zero (no third positive input) {np.mean((gT <= gM)[b & (near < .05)] & (T <= 0)[b & (near < .05)]):.2f}, the maximum {np.mean((gM < gT)[b & (near < .05)]):.2f}")
txt = "\n".join(out); print(txt); (HERE / f"runner_mistakes_resolution{'' if SEED == 2310 else '_' + str(SEED)}.txt").write_text(txt + "\n", encoding="utf-8")
