"""Runner, 2026-12-30 (angle 'Other networks'). Step 10: net 574 step by step on simple sequences.
Neurons in fixed units: 13 and 4 in input units (13 = M, 4 = S), the detectors with |w| = 1, the others with rms activity 1 at M = 1.
Output: o10_story574.txt"""
import numpy as np

from nets import HERE, load

j = 574; P = load(); w, W, U = P["w"][j].copy(), P["W"][j].copy(), P["U"][j].copy(); rng = np.random.default_rng(91); X = rng.standard_normal((50_000, 9)); h = np.zeros((len(X), 16))
for t in range(9):
    h = np.maximum(X[:, t, None] * w + h @ W.T, 0)
M = X.max(1); k = np.sort(X, 1)[:, -2] > .2 * M; c = np.sqrt(((h[k] / M[k, None]) ** 2).mean(0)); c[[0, 3, 15]] = w[[0, 3, 15]]
e = np.zeros(16); one = np.maximum(w, 0)
for _ in range(6):
    one = np.maximum(W @ one, 0)
c[13] = one[13]; two = np.maximum(np.maximum(w, 0) @ W.T + w, 0)                                         # 13 = 1 after a lone 1;  4 = 1 after two equal 1s
for _ in range(6):
    two = np.maximum(W @ two, 0)
c[4] = two[4]; w, W, U = w / c, W / c[:, None] * c[None], U * c
ORDER = [13, 4, 15, 0, 3, 9, 8, 11, 5, 1, 10, 6, 14, 12, 2, 7]; out = ["units (activity of the network per printed unit): " + ", ".join(f"{n}: {c[n]:.3g}" for n in ORDER)]


def show(x, title):
    h = np.zeros(16); out.extend(["", title, "  x_t   | " + " ".join(f"{n:5d}" for n in ORDER) + " | scores / own unit, by input x_0, x_1, ... (best old one marked)"])
    for t, v in enumerate(x):
        h = np.maximum(v * w + W @ h, 0); s = (U @ h)[9 - t:]; a = int(np.argmax(s)); base = np.sort(s)[-1]
        out.append(f" {v:+5.2f}  | " + " ".join(f"{z:5.2f}" if z > .005 else "   . " for z in h[ORDER]) + " | " + " ".join(f"{(z - base):+6.0f}" + ("*" if i == a else " ") for i, z in enumerate(s)))


show([1] + [0] * 9, "a lone 1"); show([1, .5] + [0] * 8, "runner-up 0.5 one step after the maximum"); show([1, 0, 0, .5] + [0] * 6, "runner-up 0.5 three steps after the maximum")
show([.5, 1] + [0] * 8, "overtaking after one step"); show([.5, 0, 0, 1] + [0] * 6, "overtaking after three steps"); show([1, 0, 0, .5, 0, 0, 1.2, 0, 0, 0], "maximum, runner-up, new maximum")
out += ["", "W (rows = reader), these units:", "        " + " ".join(f"{n:6d}" for n in ORDER)] + [f"   {n:2d}   " + " ".join(f"{v:+6.2f}" if abs(v) >= .05 else "    . " for v in W[n, ORDER]) + f"   w {w[n]:+.2f}" for n in ORDER]
txt = "\n".join(out); print(txt); (HERE / "o10_story574.txt").write_text(txt + "\n", encoding="utf-8")
