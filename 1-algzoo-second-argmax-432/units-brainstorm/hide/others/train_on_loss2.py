"""Runner, 2026-12-30.  Follows train_on_loss.txt.  Can a hand-built network (Alder's formulas, spread 0.01) have both a high accuracy and a low training loss, if its margin and its score scale are chosen for the loss?
Uniform inputs.  Trained networks: ours 0.188 (93.8%), best other 0.165 (95.8%), hand-built and trained on 0.185 (95.6%).   Guess: yes, below 0.15 with a margin of 0.3 leads or more, at 97% or better; then the loss does not prefer the worse network, training just does not find the better one.   Output: train_on_loss2.txt"""
import sys

import numpy as np

sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/linda/VS Code Workspace/Builder/hide")
from build import build                                                  # noqa: E402

from nets import HERE                                                   # noqa: E402
from spread_lib import run                                              # noqa: E402

X = np.random.default_rng(32).uniform(-1, 1, (60_000, 10)); y = np.argsort(-X, 1)[:, 1]; R = np.arange(len(X)); ks = (.1, .15, .25, .4, .6, .8, 1, 1.4, 2, 3); out = [f"{'spread':>6s} {'margin':>6s} {'accuracy':>8s} | loss at score scale (1 = 62 points per input unit) " + " ".join(f"{k:6.2f}" for k in ks) + " | best"]
for A in (.01, .3):
    for mu in (.07, .15, .26, .4, .6, .8):
        w, W, U = build(A=A, mu=mu); s = run(w, W, X) @ U.T; s -= s.max(1, keepdims=True); L = [np.mean(np.log(np.exp(k * s).sum(1)) - k * s[R, y]) for k in ks]; out.append(f"{A:6.2f} {mu:6.2f} {np.mean(s.argmax(1) == y):8.4f} | {'':50s} " + " ".join(f"{v:6.3f}" for v in L) + f" | {min(L):.3f}")
txt = "\n".join(out); print(txt); (HERE / "train_on_loss2.txt").write_text(txt + "\n", encoding="utf-8")
