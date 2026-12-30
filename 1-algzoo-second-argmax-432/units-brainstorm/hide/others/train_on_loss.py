"""Runner, 2026-12-30.  Follows train_on_summary.txt: the hand-built network (spread 0.01) falls from 98.3 to 96% even at small learning rates.  Training noise, or does the training loss prefer the worse network?
Cross-entropy (what is trained) and accuracy on uniform inputs (what it is trained on), at the start and at the end (rate 0.00015, best of 4), also with all scores multiplied by the factor that gives the lowest loss.   Output: train_on_loss.txt"""
import numpy as np

from nets import HERE
from spread_lib import run

X = np.random.default_rng(31).uniform(-1, 1, (150_000, 10)); y = np.argsort(-X, 1)[:, 1]; R = np.arange(len(X)); d = np.load(HERE / "train_on_0.00015.npz"); ns = int(d["seeds"]); out = [f"{'start':14s} {'':6s} {'accuracy':>8s} {'loss':>7s} {'best scale':>10s} {'loss there':>10s} {'loss from its mistakes':>23s} {'size of a mistake (median score gap)':>37s}"]
def ce(s):
    s = s - s.max(1, keepdims=True); return np.log(np.exp(s).sum(1)) - s[R, y]
for i, nm in enumerate(d["names"]):
    b = i * ns + int(d["acc"][-1, 1, i * ns:(i + 1) * ns].argmax())
    for when, q in (("start", 0), ("end", -1)):
        w, W, U = (d[k][q, b].astype(float) for k in ("w", "W", "U")); s = run(w, W, X) @ U.T; bad = s.argmax(1) != y; ks = np.array([.1, .15, .25, .4, .6, .8, 1, 1.25, 1.6, 2, 3]); L = [ce(k * s).mean() for k in ks]; j = int(np.argmin(L)); l = ce(s); gap = (s.max(1) - s[R, y])[bad]
        out.append(f"{str(nm) if not q else '':14s} {when:6s} {1 - bad.mean():8.4f} {l.mean():7.4f} {ks[j]:10.2f} {L[j]:10.4f} {l[bad].sum() / l.sum():23.2f} {np.median(gap):20.2f}, 95%: {np.quantile(gap, .95):.1f}")
txt = "\n".join(out); print(txt); (HERE / "train_on_loss.txt").write_text(txt + "\n", encoding="utf-8")
