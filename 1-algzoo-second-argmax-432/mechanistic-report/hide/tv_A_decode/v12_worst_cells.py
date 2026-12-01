"""v12: the cells (a_M, a_S) in which the tape's linear decoder of a_S fails (v9 part B).  My own code, seed 1212.
Quiet final states of 600,000 N(0,1) sequences; first 75% train, rest test.  Per cell, on the test states:
   net      the network's answer = runner-up position
   tape     top entry of the tape piece of the scores among ages >= 2 = runner-up position (no training)
   lin      the linear decoder (logistic regression on c/|c|, all cells together) names a_S
   own      a linear decoder trained on the states with this a_M only names a_S (is the failure only the pooling over a_M?)
   names    what the pooled linear decoder names most often, and how often it names the maximum's age / the third's age
   no tape  the network's answer with the tape set to zero = runner-up position
Output: v12_worst_cells.txt"""
from vcommon import *
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

out = Tee(__file__.replace(".py", ".txt"))
x, h, st = quiet_final(600_000, 1212)
M, S, T3, aM, aS, aT, pM, pS = (st[k] for k in ("M", "S", "T", "aM", "aS", "aT", "pM", "pS"))
B = len(x); ntr = int(0.75 * B); te = np.arange(B) >= ntr; c = tape_coords(h); X = c / np.linalg.norm(c, axis=1, keepdims=True)
logit = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=400))
pred = logit().fit(X[:ntr], aS[:ntr]).predict(X)


def own(a):
    k = aM == a
    return a, logit().fit(X[k & ~te], aS[k & ~te]).predict(X[k])


po = np.zeros(B, int)
for a, p in Parallel(n_jobs=8)(delayed(own)(a) for a in range(2, 10)): po[aM == a] = p
net = answer(h) == pS; tape = (tape13(c) @ U[:, ORD].T)[:, :8].argmax(1) == pS; zero = answer(set_tape(h, 0 * c)) == pS
out(f"quiet final states {B} (seed 1212); test {te.sum()}.  All test states: net {net[te].mean():.3f}, tape piece {tape[te].mean():.3f}, "
    f"pooled linear decoder {(pred == aS)[te].mean():.3f}, decoders per a_M {(po == aS)[te].mean():.3f}")
out("cells sorted by the pooled linear decoder (worst 10, then the best 3)")
out("   a_M a_S      n |   net  tape   lin   own | lin names most often (share) | names a_M | names a_T | no tape")
cells = sorted(((pred == aS)[te & (aM == a) & (aS == b)].mean(), a, b) for a in range(2, 10) for b in range(2, 10) if a != b)
for _, a, b in cells[:10] + cells[-3:]:
    k = te & (aM == a) & (aS == b); v, n = np.unique(pred[k], return_counts=True)
    out(f"   {a:3d} {b:3d} {k.sum():6d} | {net[k].mean():.3f} {tape[k].mean():.3f} {(pred == aS)[k].mean():.3f} {(po == aS)[k].mean():.3f} | "
        f"{v[n.argmax()]:3d} ({n.max() / k.sum():.2f}){'':17s} | {(pred == aM)[k].mean():9.3f} | {(pred == aT)[k].mean():9.3f} | {zero[k].mean():.3f}")
out("by a_S - a_M (positive: the runner-up arrived before the maximum), test states:  n | net | tape | lin | own | no tape")
for dl in range(-7, 8):
    k = te & (aS - aM == dl)
    if dl: out(f"   {dl:+d}  {k.sum():6d} | {net[k].mean():.3f} | {tape[k].mean():.3f} | {(pred == aS)[k].mean():.3f} | {(po == aS)[k].mean():.3f} | {zero[k].mean():.3f}")
out("network's answer with the tape set to zero = runner-up position (all quiet final states), rows a_M = 2..9, columns a_S = 2..9; overall %.3f" % zero.mean())
for a in range(2, 10):
    out(f"   a_M = {a}: " + "  ".join("  -  " if b == a else f"{zero[(aM == a) & (aS == b)].mean():.3f}" for b in range(2, 10)))
prevmax = np.where(np.arange(10)[None] < pM[:, None], x, -np.inf).argmax(1)             # position of the maximum overtaken by M
isprev = (pM > 0) & (prevmax == pS)
out(f"runner-up IS the overtaken maximum (largest input before M): share {isprev.mean():.3f}; no-tape answer = runner-up there {zero[isprev].mean():.3f}, elsewhere {zero[~isprev].mean():.3f}")
